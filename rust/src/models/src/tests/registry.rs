// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The built-in registry as a whole: its consistency, its public surface, and
//! which implementations `auto` selects for real models.

use std::fmt::Write as _;
use std::sync::Arc;

use expect_test::{expect, expect_file};
use itertools::Itertools as _;
use llm_multimodal::ModelMetadata;
use thiserror_ext::AsReport as _;
use vllm_chat::multimodal::test_util;
use vllm_chat::{ParserSelection, Registry, RendererContext, RendererSelection};
use vllm_parser::unified::ResponseTemplate;
use vllm_tokenizer::DynTokenizer;
use vllm_tokenizer::test_utils::TestTokenizer;

use crate::registry;
use crate::test_utils::lookup_spec;

/// A tokenizer with every marker token the built-in renderers and parsers
/// look up at construction.
fn tokenizer() -> DynTokenizer {
    let special = [
        // DeepSeek
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜System｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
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
        // Harmony
        "<|return|>",
        "<|channel|>",
        "<|end|>",
        "<|call|>",
        // Harmony and Muse
        "<|start|>",
        "<|message|>",
        // Muse
        "<|eom|>",
        "<|eot|>",
        // GLM
        "[gMASK]",
        "<sop>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|observation|>",
        // Ergo
        "<ctrl0>",
        "<ctrl1>",
        "<ctrl2>",
        "<ctrl3>",
        "<ctrl4>",
        "<ctrl100>",
        "<eos>",
    ];
    let regular = [
        // Delimited reasoning
        "<think>",
        "</think>",
        "<|START_THINKING|>",
        "<|END_THINKING|>",
        "◁think▷",
        "◁/think▷",
        "<mm:think>",
        "</mm:think>",
        "<seed:think>",
        "</seed:think>",
        "[THINK]",
        "[/THINK]",
        // GLM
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
        // Gemma 4
        "<|channel>",
        "<channel|>",
        // Inkling
        "<|message_user|>",
        "<|message_model|>",
        "<|message_system|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_image|>",
        "<|content_model_end_sampling|>",
        "<|content_audio_input|>",
        "<|content_thinking|>",
        "<|content_xml|>",
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
        "<|audio_end|>",
        // Kimi K3
        "<|open|>",
        "<|close|>",
        "<|sep|>",
        "<|end_of_msg|>",
        // HY, whose markers take the suffix of its lowest-ID marker in the
        // tokenizer: none here, since that is `<think>`.
        "<tool_calls>",
        "</tool_calls>",
        "<tool_sep>",
    ];
    let tokenizer = special
        .into_iter()
        .zip(1000..)
        .fold(TestTokenizer::new(), |tokenizer, (token, id)| {
            tokenizer.with_special_token(token, id)
        });
    Arc::new(
        regular.into_iter().zip(2000..).fold(tokenizer, |tokenizer, (token, id)| {
            tokenizer.with_regular_token(token, id)
        }),
    )
}

/// A `response_template` for the parsers that read one (`hf`, `beam`).
fn response_template() -> Result<Arc<ResponseTemplate>, vllm_parser::unified::HfTemplateError> {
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

/// Every registration takes effect and builds: a row whose name, alias, or
/// `auto` rule is broken, or whose implementation fails to construct, fails
/// here rather than when a user selects it.
#[test]
fn builtin_registry_is_valid_and_builds_every_entry() {
    let registry = registry();
    registry.validate().unwrap();

    let mut failures = Vec::new();
    for name in registry.renderers.names().sorted() {
        // Renderers that branch on the model type are built for each one.
        let mut model_types: Vec<_> = (registry.renderers.model_type_rules())
            .filter(|(_, target)| *target == name)
            .map(|(model_type, _)| model_type)
            .sorted()
            .collect();
        if model_types.is_empty() {
            model_types.push("");
        }
        for model_type in model_types {
            let create = registry.renderers.get(name).unwrap();
            if let Err(error) = create(RendererContext {
                model_type,
                tokenizer: tokenizer(),
                default_chat_template_kwargs: Default::default(),
            }) {
                failures.push(format!(
                    "renderer {name} ({model_type}): {}",
                    error.to_report_string()
                ));
            }
        }
    }
    for name in registry.tool_parsers.names().sorted() {
        if let Err(error) = registry.tool_parsers.create(name, &[], tokenizer()) {
            failures.push(format!("tool parser {name}: {}", error.to_report_string()));
        }
    }
    for name in registry.reasoning_parsers.names().sorted() {
        if let Err(error) = registry.reasoning_parsers.create(name, tokenizer()) {
            failures.push(format!(
                "reasoning parser {name}: {}",
                error.to_report_string()
            ));
        }
    }
    for name in registry.unified_parsers.names().sorted() {
        if let Err(error) =
            registry.unified_parsers.create(name, &[], tokenizer(), &response_template())
        {
            failures.push(format!(
                "unified parser {name}: {}",
                error.to_report_string()
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Write one selectable registry: its names, aliases, and `auto` rules in
/// the order `auto` consults them (model type first, then model-ID
/// substrings in order).
fn write_registry<C>(out: &mut String, title: &str, registry: &Registry<C>) {
    writeln!(out, "## {title}").unwrap();
    for name in registry.names().sorted() {
        writeln!(out, "name        {name}").unwrap();
    }
    for (alias, name) in registry.aliases().sorted() {
        writeln!(out, "alias       {alias} -> {name}").unwrap();
    }
    for (model_type, name) in registry.model_type_rules().sorted() {
        writeln!(out, "model type  {model_type} -> {name}").unwrap();
    }
    for (substring, name) in registry.model_id_rules() {
        writeln!(out, "model ID    \"{substring}\" -> {name}").unwrap();
    }
    writeln!(out).unwrap();
}

/// The public surface of the built-in families: every name a user can pass
/// on the command line, every alias, and every `auto` rule. Renaming or
/// dropping one breaks deployments, so each change shows here for review.
#[test]
fn builtin_registry_surface() {
    let registry = registry();
    let mut out = String::new();
    write_registry(
        &mut out,
        "renderers (--tokenizer-mode)",
        &registry.renderers,
    );
    write_registry(
        &mut out,
        "tool parsers (--tool-call-parser)",
        &registry.tool_parsers,
    );
    write_registry(
        &mut out,
        "reasoning parsers (--reasoning-parser)",
        &registry.reasoning_parsers,
    );
    write_registry(
        &mut out,
        "unified parsers (--tool-call-parser and --reasoning-parser)",
        &registry.unified_parsers,
    );

    writeln!(out, "## multimodal").unwrap();
    for spec in registry.multimodal.specs() {
        writeln!(out, "spec        {}", spec.name()).unwrap();
    }
    for (model_type, target) in registry.multimodal.model_type_aliases().sorted() {
        writeln!(out, "model type  {model_type} -> {target}").unwrap();
    }
    let limits = registry.multimodal.default_item_limits();
    for (model_type, modality, limit) in limits.sorted_by_key(|item| format!("{item:?}")) {
        writeln!(out, "item limit  {model_type} {modality:?} {limit}").unwrap();
    }

    expect_file!["registry_surface.txt"].assert_eq(&out);
}

/// What `auto` selects for real model IDs and config model types, through
/// the full built-in registry. A family adds rows for its models.
#[test]
fn auto_selects_by_model_identity() {
    let models: &[(&str, &str)] = &[
        // (model ID, config `model_type`); empty when the case reads only one.
        ("deepseek-ai/DeepSeek-R1-0528", ""),
        ("deepseek-ai/DeepSeek-V3.1", ""),
        ("deepseek-ai/DeepSeek-V3.2-Exp", "deepseek_v32"),
        ("deepseek-ai/DeepSeek-V4", "deepseek_v4"),
        ("deepseek-ai/DeepSeek-V4-Chat", ""),
        ("deepseek_v4", ""),
        // `deepseek-v4.1` must precede `deepseek-v4`.
        ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseek_v41"),
        ("Qwen/Qwen2-1.5B-Instruct", ""),
        ("Qwen/Qwen2.5-0.5B-Instruct", ""),
        ("Qwen/Qwen2.5-Coder-7B-Instruct", ""),
        // QwQ uses DeepSeek-R1's reasoning format.
        ("Qwen/QwQ-32B", ""),
        ("Qwen/Qwen3-0.6B", ""),
        ("Qwen/Qwen3-8B", ""),
        ("Qwen/Qwen3-Coder-30B", ""),
        ("Qwen/Qwen3.5-0.8B", ""),
        ("Qwen/Qwen4-35B-A3B", "qwen4_moe"),
        ("NousResearch/Hermes-3-Llama-3.1-8B", ""),
        ("meta-llama/Llama-3.1-8B-Instruct", ""),
        ("meta-llama-3.2-3b-instruct", ""),
        ("meta-llama-4-maverick", ""),
        // Only InternLM2 uses the InternLM2 format: InternLM v1 and InternLM3
        // are Llama-architecture, and Intern-S1 has a parser of its own.
        ("internlm/internlm2-chat-7b", ""),
        ("internlm/internlm2_5-7b-chat", ""),
        ("internlm/internlm-chat-7b", ""),
        ("internlm/internlm3-8b-instruct", ""),
        ("internlm/Intern-S1", ""),
        ("internlm/Intern-S1-Pro", ""),
        // Most Mistral tokenizers have no `[THINK]` token, so the `mistral`
        // reasoning parser stays opt-in.
        ("mistralai/Mistral-7B-Instruct-v0.3", ""),
        ("XiaomiMiMo/MiMo-V2.5", ""),
        ("XiaomiMiMo/MiMo-V2.5-Pro", ""),
        ("zai-org/GLM-4.5", ""),
        ("zai-org/GLM-4.6", ""),
        ("glm-4.7", ""),
        ("zai-org/GLM-4.7-Flash", ""),
        ("zai-org/GLM-5-32B-Chat", ""),
        ("zai-org/GLM-5.1-32B-Instruct", ""),
        // GLM-5.3 shares `glm_moe_dsa` with GLM-5 through GLM-5.2, whose
        // templates differ, so only its multimodal `glm5_next` selects the
        // native renderer.
        ("zai-org/GLM-5.2-FP8", "glm_moe_dsa"),
        ("", "glm5_next"),
        ("ibm-granite/granite-4.0-h-tiny", ""),
        ("moonshotai/Kimi-K2.5", ""),
        ("moonshotai/Kimi-K3", "kimi_k3"),
        ("", "kimi_k31"),
        ("MiniMax/MiniMax-M2-01", ""),
        ("org/mm-m2-base", ""),
        ("MiniMax/MiniMax-M3-Text", ""),
        ("MiniMaxAI/Minimax-M3-preview", ""),
        ("org/mm-m3-base", ""),
        // `step-3p5` and `step3p5` must precede `step3`.
        ("step-3p5-instruct", ""),
        ("step3p5", ""),
        ("step-3.5-base", ""),
        ("step3-base", ""),
        ("stepfun-ai/Step-5-Preview", ""),
        ("ByteDance-Seed/Seed-OSS-36B-Instruct", ""),
        ("seedoss-7b", ""),
        ("google/gemma-4-27b-it", ""),
        ("thinkingmachines/Inkling", "inkling_mm_model"),
        ("", "inkling2_loop"),
        ("Amazon-FMR/Ergo", "ergo"),
        ("meta-models/Muse-Spark-open-816B-A42B-NVFP4", ""),
        // Automatic parser selection for existing Glimmer deployments stays
        // unchanged.
        ("meta-models/Muse-Glimmer-30B", ""),
        ("tencent/Hy4-preview", ""),
        ("openai/gpt-oss-20b", "gpt_oss"),
    ];

    let registry = registry();
    let auto = ParserSelection::Auto;
    let mm_tokenizer = test_util::TestTokenizer::new(&[]);
    let mut rows = vec![
        [
            "model ID",
            "model type",
            "renderer",
            "tool",
            "reasoning",
            "unified",
            "mm spec",
        ]
        .map(str::to_string),
    ];
    for &(model_id, model_type) in models {
        let renderer =
            match registry.renderers.resolve(&RendererSelection::Auto, model_type, model_id) {
                Ok(Some((name, _))) => name,
                Ok(None) => RendererSelection::HF_LITERAL,
                Err(error) => panic!("{model_id} {model_type}: {error}"),
            };
        let tool = registry.resolve_tool_parser(&auto, model_id);
        let reasoning = registry.resolve_reasoning_parser(&auto, model_id);
        let unified = [tool, reasoning]
            .into_iter()
            .flatten()
            .find(|name| registry.unified_parsers.contains(name));
        // A unified parser serves both dimensions.
        let (tool, reasoning) = match unified {
            Some(_) => (None, None),
            None => (tool, reasoning),
        };
        let config = serde_json::json!({"model_type": model_type});
        let spec = lookup_spec(&ModelMetadata {
            model_id,
            tokenizer: &mm_tokenizer,
            config: &config,
        });
        let cell = |value: Option<&str>| value.unwrap_or("-").to_string();
        rows.push([
            cell(Some(model_id).filter(|id| !id.is_empty())),
            cell(Some(model_type).filter(|model_type| !model_type.is_empty())),
            renderer.to_string(),
            cell(tool),
            cell(reasoning),
            cell(unified),
            cell(spec.map(|spec| spec.name())),
        ]);
    }

    let widths: Vec<_> = (0..rows[0].len())
        .map(|column| rows.iter().map(|row| row[column].chars().count()).max().unwrap())
        .collect();
    let table = rows
        .iter()
        .map(|row| {
            let cells = row.iter().zip(&widths).map(|(cell, &width)| format!("{cell:width$}"));
            cells.collect::<Vec<_>>().join("  ").trim_end().to_string()
        })
        .join("\n");
    expect![[r#"
        model ID                                     model type        renderer      tool          reasoning     unified        mm spec
        deepseek-ai/DeepSeek-R1-0528                 -                 hf            deepseek_v3   deepseek_r1   -              -
        deepseek-ai/DeepSeek-V3.1                    -                 hf            deepseek_v31  deepseek_v3   -              -
        deepseek-ai/DeepSeek-V3.2-Exp                deepseek_v32      deepseek_v32  deepseek_v32  deepseek_v3   -              -
        deepseek-ai/DeepSeek-V4                      deepseek_v4       deepseek_v4   deepseek_v4   deepseek_v4   -              -
        deepseek-ai/DeepSeek-V4-Chat                 -                 hf            deepseek_v4   deepseek_v4   -              -
        deepseek_v4                                  -                 hf            deepseek_v4   deepseek_v4   -              -
        deepseek-ai/DeepSeek-V4.1-Flash              deepseek_v41      deepseek_v41  deepseek_v41  deepseek_v41  -              deepseek_v41
        Qwen/Qwen2-1.5B-Instruct                     -                 hf            -             -             -              -
        Qwen/Qwen2.5-0.5B-Instruct                   -                 hf            qwen3_json    -             -              -
        Qwen/Qwen2.5-Coder-7B-Instruct               -                 hf            qwen3_json    -             -              -
        Qwen/QwQ-32B                                 -                 hf            qwen3_json    deepseek_r1   -              -
        Qwen/Qwen3-0.6B                              -                 hf            qwen3_json    qwen3         -              -
        Qwen/Qwen3-8B                                -                 hf            qwen3_json    qwen3         -              -
        Qwen/Qwen3-Coder-30B                         -                 hf            qwen3_coder   qwen3         -              -
        Qwen/Qwen3.5-0.8B                            -                 hf            qwen3_coder   qwen3         -              qwen3_vl
        Qwen/Qwen4-35B-A3B                           qwen4_moe         qwen4         qwen4         qwen4         -              qwen3_vl
        NousResearch/Hermes-3-Llama-3.1-8B           -                 hf            hermes        -             -              -
        meta-llama/Llama-3.1-8B-Instruct             -                 hf            llama3_json   -             -              -
        meta-llama-3.2-3b-instruct                   -                 hf            llama3_json   -             -              -
        meta-llama-4-maverick                        -                 hf            llama4_json   -             -              llama4
        internlm/internlm2-chat-7b                   -                 hf            internlm      -             -              -
        internlm/internlm2_5-7b-chat                 -                 hf            internlm      -             -              -
        internlm/internlm-chat-7b                    -                 hf            -             -             -              -
        internlm/internlm3-8b-instruct               -                 hf            -             -             -              -
        internlm/Intern-S1                           -                 hf            -             -             -              -
        internlm/Intern-S1-Pro                       -                 hf            -             -             -              -
        mistralai/Mistral-7B-Instruct-v0.3           -                 hf            mistral       -             -              -
        XiaomiMiMo/MiMo-V2.5                         -                 hf            mimo          mimo          -              -
        XiaomiMiMo/MiMo-V2.5-Pro                     -                 hf            mimo          mimo          -              -
        zai-org/GLM-4.5                              -                 hf            glm45         glm45         -              -
        zai-org/GLM-4.6                              -                 hf            glm45         glm45         -              -
        glm-4.7                                      -                 hf            glm47         glm47         -              -
        zai-org/GLM-4.7-Flash                        -                 hf            glm47         glm47         -              -
        zai-org/GLM-5-32B-Chat                       -                 hf            glm47         glm47         -              -
        zai-org/GLM-5.1-32B-Instruct                 -                 hf            glm47         glm47         -              -
        zai-org/GLM-5.2-FP8                          glm_moe_dsa       hf            glm47         glm47         -              -
        -                                            glm5_next         glm5_next     -             -             -              glm53_flash
        ibm-granite/granite-4.0-h-tiny               -                 hf            granite4      -             -              -
        moonshotai/Kimi-K2.5                         -                 hf            kimi_k2       kimi_k2       -              kimi_k25
        moonshotai/Kimi-K3                           kimi_k3           kimi_k3       -             -             kimi_k3        kimi_k3
        -                                            kimi_k31          kimi_k3       -             -             -              kimi_k3
        MiniMax/MiniMax-M2-01                        -                 hf            minimax_m2    minimax_m2    -              -
        org/mm-m2-base                               -                 hf            minimax_m2    minimax_m2    -              -
        MiniMax/MiniMax-M3-Text                      -                 hf            minimax_m3    minimax_m3    -              minimax_m3
        MiniMaxAI/Minimax-M3-preview                 -                 hf            minimax_m3    minimax_m3    -              minimax_m3
        org/mm-m3-base                               -                 hf            minimax_m3    minimax_m3    -              -
        step-3p5-instruct                            -                 hf            -             step3p5       -              -
        step3p5                                      -                 hf            -             step3p5       -              -
        step-3.5-base                                -                 hf            -             step3p5       -              -
        step3-base                                   -                 hf            -             step3         -              -
        stepfun-ai/Step-5-Preview                    -                 hf            step5         step5         -              -
        ByteDance-Seed/Seed-OSS-36B-Instruct         -                 hf            seed_oss      seed_oss      -              -
        seedoss-7b                                   -                 hf            seed_oss      seed_oss      -              -
        google/gemma-4-27b-it                        -                 hf            -             -             gemma4         gemma4
        thinkingmachines/Inkling                     inkling_mm_model  inkling       -             -             inkling        inkling
        -                                            inkling2_loop     inkling       -             -             -              inkling2
        Amazon-FMR/Ergo                              ergo              ergo          -             -             ergo           -
        meta-models/Muse-Spark-open-816B-A42B-NVFP4  -                 hf            -             -             muse           muse_spark
        meta-models/Muse-Glimmer-30B                 -                 hf            -             -             -              -
        tencent/Hy4-preview                          -                 hf            -             -             hy_v4          -
        openai/gpt-oss-20b                           gpt_oss           harmony       -             -             openai_gptoss  -"#]].assert_eq(&table);
}
