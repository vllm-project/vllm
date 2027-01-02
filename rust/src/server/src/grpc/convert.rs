// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Conversion between gRPC protobuf types and internal `vllm-text`
//! request/response types.

use std::num::NonZeroU32;

use serde::de::DeserializeOwned;
use thiserror_ext::AsReport;
use tonic::Status;
use uuid::Uuid;
use vllm_engine_core_client::protocol::dtype::TensorDtype;
use vllm_engine_core_client::protocol::handshake::EngineCoreReadyResponse;
use vllm_engine_core_client::protocol::kv_hints::{KvHintAction, KvHintsEnvelope};
use vllm_engine_core_client::protocol::output::StopReason;
use vllm_engine_core_client::protocol::request::ReasoningParserKwargs;
use vllm_engine_core_client::protocol::sampling::RepetitionDetectionParams;
use vllm_engine_core_client::protocol::sampling_mask::SamplingMask;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputsParams;
use vllm_engine_core_client::protocol::tensor::WireTensor;
use vllm_llm::{PromptCacheUsage, PromptEmbeds};
use vllm_remote_llm::engine_error_to_status;
use vllm_text::{
    DecodedLogprobs, DecodedPromptLogprobs, FinishReason, Finished, Prompt, PromptTruncation,
    PromptTruncationLimit, SamplingParams, TextDecodeOptions, TextRequest, TruncationSide,
};

use super::pb;
use crate::model_names::ServedModelNames;

fn kv_hints_from_proto(hints: pb::KvHintsEnvelope) -> Result<KvHintsEnvelope, Status> {
    let actions = hints
        .actions
        .into_iter()
        .map(|action| {
            let payload = json_object!(action, kv_hint_action::payload)?.unwrap_or_default();
            Ok(KvHintAction {
                action_id: action.action_id,
                action_type: action.action_type,
                action_version: action.action_version,
                payload,
            })
        })
        .collect::<Result<_, Status>>()?;
    Ok(KvHintsEnvelope {
        protocol_version: hints.protocol_version,
        message_id: hints.message_id,
        actions,
    })
}

// ========================================================================================
// Request conversion
// ========================================================================================

/// Convert a gRPC `GenerateRequest` into the internal `TextRequest`.
///
/// `req.model` must be accepted by `served_model_names`; otherwise the request
/// is rejected with `NotFound`. An empty string is treated as "unset" (proto3
/// default) and accepted.
pub fn to_text_request(
    req: pb::GenerateRequest,
    stream: bool,
    served_model_names: &ServedModelNames,
    ready: &[&EngineCoreReadyResponse],
) -> Result<TextRequest, Status> {
    if !served_model_names.accepts(Some(&req.model)) {
        return Err(Status::not_found(format!(
            "model `{}` not found",
            req.model
        )));
    }

    // Proto3 uses zero as unset; positive values select fixed left truncation.
    // The -1 input-budget sentinel is outside the uint32 field domain.
    let prompt_truncation = (req.truncate_prompt_tokens != 0).then_some(PromptTruncation {
        limit: PromptTruncationLimit::Fixed(u64::from(req.truncate_prompt_tokens)),
        side: TruncationSide::Left,
    });

    let prompt = match req.prompt {
        Some(pb::generate_request::Prompt::Text(text)) => Prompt::Text(text),
        Some(pb::generate_request::Prompt::TokenIds(ids)) => Prompt::TokenIds(ids.ids),
        Some(pb::generate_request::Prompt::PromptEmbeds(embeds)) => Prompt::Embeddings(
            prompt_embeds_from_proto(embeds, ready, req.response.as_ref())?,
        ),
        None => return Err(Status::invalid_argument("prompt is required")),
    };

    let request_id = if req.request_id.is_empty() {
        Uuid::new_v4().to_string()
    } else {
        req.request_id
    };
    let session_id = req.session_id.filter(|s| !s.is_empty());
    let kv_hints = req.kv_hints.map(kv_hints_from_proto).transpose()?;
    let reasoning_gate = req.engine_reasoning_gate.unwrap_or_default();

    let sampling = req.sampling.as_ref();
    let decoding = req.decoding.as_ref();
    let stopping = req.stopping.as_ref();
    let response = req.response.as_ref();
    let kv = req.kv.as_ref();

    let mut sampling_params =
        build_sampling_params(req.temperature, sampling, decoding, stopping, response)?;
    sampling_params.vllm_xargs = req
        .extra_args_json
        .as_deref()
        .map(|json| parse_json_object("extra_args_json", json))
        .transpose()?;
    sampling_params.watermarking = req.watermarking;
    sampling_params.stream_interval = req
        .stream_interval
        .map(NonZeroU32::try_from)
        .transpose()
        .map_err(|_| Status::invalid_argument("stream_interval must be at least 1"))?;

    // Thread KVCacheParameters → SamplingParams fields.
    if let Some(kv) = kv {
        // Thread kv_transfer_params through vllm_xargs, matching the HTTP route
        // convention.
        let kv_json: Option<serde_json::Map<_, _>> =
            json_object!(kv, kv_cache_parameters::kv_transfer_params)?;
        if let Some(kv_json) = kv_json {
            let map = sampling_params.vllm_xargs.get_or_insert_with(Default::default);
            map.insert("kv_transfer_params".to_string(), kv_json.into());
        }
        let ec_json: Option<serde_json::Map<_, _>> =
            json_object!(kv, kv_cache_parameters::ec_transfer_params)?;
        if let Some(ec_json) = ec_json {
            let map = sampling_params.vllm_xargs.get_or_insert_with(Default::default);
            map.insert("ec_transfer_params".to_string(), ec_json.into());
        }
        if kv.bypass_prefix_cache {
            sampling_params.skip_reading_prefix_cache = Some(true);
        }
    }

    let decode_options = TextDecodeOptions {
        skip_special_tokens: response.and_then(|options| options.skip_special_tokens),
        include_stop_str_in_output: stopping.is_some_and(|s| s.include_stop_strings),
        stop_strings: stopping.map(|s| &s.stop_strings).filter(|ss| !ss.is_empty()).cloned(),
        min_tokens: stopping.map_or(0, |s| s.min_new_tokens),
        detokenize: response.and_then(|options| options.output_text).unwrap_or(true),
    };

    Ok(TextRequest {
        request_id,
        prompt,
        mm_inputs: None,
        sampling_params,
        decode_options,
        intermediate: stream,
        prompt_truncation,
        priority: req.priority,
        cache_salt: kv.map(|k| &k.cache_salt).filter(|s| !s.is_empty()).cloned(),
        add_special_tokens: true,
        data_parallel_rank: None,
        session_id,
        kv_hints,
        reasoning_parser_kwargs: ReasoningParserKwargs {
            chat_template_kwargs: json_object!(
                reasoning_gate,
                engine_reasoning_gate::chat_template_kwargs
            )?
            .unwrap_or_default(),
        },
        reasoning_ended: reasoning_gate.reasoning_ended,
        lora_request: None,
        arrival_time: None,
    })
}

const MAX_PROMPT_EMBEDS_BYTES: usize = 16 * 1024 * 1024;

fn prompt_embeds_from_proto(
    embeds: pb::PromptEmbeds,
    ready: &[&EngineCoreReadyResponse],
    response: Option<&pb::ResponseOptions>,
) -> Result<PromptEmbeds, Status> {
    let invalid = |message: &str| Status::invalid_argument(format!("prompt_embeds: {message}"));
    if response
        .is_some_and(|r| r.prompt_token_ids || r.prompt_logprobs || r.prompt_candidates.is_some())
    {
        return Err(invalid(
            "prompt logprobs and prompt token IDs are not supported",
        ));
    }
    let pb::PromptEmbeds {
        embeddings,
        token_ids,
        is_token_ids,
    } = embeds;
    let tensor = embeddings.ok_or_else(|| invalid("embeddings is required"))?;
    let dtype = match tensor.dtype() {
        pb::TensorDtype::Float32 => TensorDtype::F32,
        pb::TensorDtype::Float16 => TensorDtype::F16,
        pb::TensorDtype::Bfloat16 => TensorDtype::Bf16,
        pb::TensorDtype::Unspecified => return Err(invalid("unknown or unspecified tensor dtype")),
    };
    let [rows, hidden] = tensor.shape[..] else {
        return Err(invalid("expected a rank-2 tensor"));
    };
    let rows = usize::try_from(rows).map_err(|_| invalid("num_tokens out of range"))?;
    let hidden = usize::try_from(hidden).map_err(|_| invalid("hidden_size out of range"))?;
    if rows == 0 || hidden == 0 {
        return Err(invalid("num_tokens and hidden_size must be nonzero"));
    }
    if ready.is_empty() {
        return Err(invalid("no engine is ready"));
    }
    for engine in ready {
        engine
            .validate_prompt_embeds(rows, hidden)
            .map_err(|message| invalid(&message))?;
    }
    if tensor.data.len() > MAX_PROMPT_EMBEDS_BYTES {
        return Err(invalid("tensor data exceeds 16 MiB"));
    }
    let mut data = tensor.data;
    if cfg!(target_endian = "big") {
        for element in data.chunks_exact_mut(dtype.element_size()) {
            element.reverse();
        }
    }
    let tensor = WireTensor::from_raw(dtype, vec![rows, hidden], data);
    if token_ids.is_empty() && is_token_ids.is_empty() {
        PromptEmbeds::pure(tensor)
    } else {
        PromptEmbeds::mixed(tensor, token_ids, is_token_ids)
    }
    .map_err(|err| Status::invalid_argument(err.to_string()))
}

fn build_sampling_params(
    temperature: Option<f32>,
    sampling: Option<&pb::RandomSampling>,
    decoding: Option<&pb::DecodingParameters>,
    stopping: Option<&pb::StoppingCriteria>,
    response: Option<&pb::ResponseOptions>,
) -> Result<SamplingParams, Status> {
    // Preserve explicit values; omitted fields inherit model defaults during lowering.
    let mut params = SamplingParams {
        temperature,
        ..SamplingParams::default()
    };

    if let Some(s) = sampling {
        // num_sequences (n > 1) is not supported yet by the TextLlm layer; the response
        // path also hardcodes SequenceOutput.index = 0, so accepting >1 would silently
        // truncate output cardinality. Reject explicitly.
        if s.num_sequences > 1 {
            return Err(Status::invalid_argument(
                "num_sequences > 1 is not supported",
            ));
        }
        params.top_k = s.top_k;
        params.top_p = s.top_p;
        params.min_p = s.min_p;
        params.seed = s.seed;
    }

    // DecodingParameters
    if let Some(d) = decoding {
        params.presence_penalty = d.presence_penalty;
        params.frequency_penalty = d.frequency_penalty;
        params.repetition_penalty = d.repetition_penalty;
        params.repetition_detection = d.repetition_detection.map(|r| RepetitionDetectionParams {
            max_pattern_size: r.max_pattern_size,
            min_pattern_size: r.min_pattern_size,
            min_count: r.min_count,
        });
        if !d.logit_bias.is_empty() {
            params.logit_bias = Some(d.logit_bias.clone());
        }
        if !d.allowed_token_ids.is_empty() {
            params.allowed_token_ids = Some(d.allowed_token_ids.clone());
        }
        if !d.bad_words_token_ids.is_empty() {
            params.bad_words_token_ids =
                Some(d.bad_words_token_ids.iter().map(|sequence| sequence.ids.clone()).collect());
        }
        let legacy = d.legacy_structured_output.as_ref().map(legacy_structured_output);
        if d.structured_output.is_some() && legacy.is_some() {
            return Err(Status::invalid_argument(
                "set decoding.structured_output or the legacy inline structured-output fields, not both",
            ));
        }
        params.structured_outputs =
            structured_output_from_proto(d.structured_output.as_ref().or(legacy.as_ref()))?;
    }

    // StoppingCriteria
    if let Some(s) = stopping {
        if s.max_new_tokens != 0 {
            params.max_tokens = Some(s.max_new_tokens);
        }
        if s.min_new_tokens != 0 {
            params.min_tokens = Some(s.min_new_tokens);
        }
        if !s.stop_token_ids.is_empty() {
            params.stop_token_ids = Some(s.stop_token_ids.clone());
        }
        params.ignore_eos = s.ignore_eos;
        params.thinking_token_budget = s.thinking_token_budget;
    }

    // ResponseOptions → logprobs
    if let Some(r) = response {
        if r.output_logprobs {
            let (count, token_ids) = candidate_logprob_spec(r.output_candidates.as_ref());
            params.logprobs = count;
            params.logprob_token_ids = token_ids;
        }
        if r.prompt_logprobs {
            // The engine-core protocol has only one shared `logprob_token_ids` field
            // for output and prompt logprobs, so a per-token-id selector for prompt
            // candidates can't be honored independently. Reject it instead of silently
            // dropping the list.
            if matches!(
                r.prompt_candidates.as_ref().and_then(|c| c.select.as_ref()),
                Some(pb::candidate_tokens::Select::TokenIds(_))
            ) {
                return Err(Status::invalid_argument(
                    "prompt_candidates token_ids selector is not supported",
                ));
            }
            let (count, _) = candidate_logprob_spec(r.prompt_candidates.as_ref());
            params.prompt_logprobs = count;
        }
    }

    Ok(params)
}

/// Map the proto `CandidateTokens` selector to a `(logprobs_count,
/// logprob_token_ids)` pair.
///
/// - `top_n(k)` → `(Some(k), None)` — return top-k candidates by probability
/// - `all` → `(Some(-1), None)` — return the full vocabulary
/// - nonempty `token_ids` → `(None, Some(ids))` — let the engine derive the count
/// - absent or empty `token_ids` → `(Some(0), None)` — return only the sampled/scored token
fn candidate_logprob_spec(
    candidates: Option<&pb::CandidateTokens>,
) -> (Option<i32>, Option<Vec<u32>>) {
    match candidates.and_then(|c| c.select.as_ref()) {
        Some(pb::candidate_tokens::Select::TopN(n)) => (Some(*n as i32), None),
        Some(pb::candidate_tokens::Select::All(true)) => (Some(-1), None),
        Some(pb::candidate_tokens::Select::TokenIds(ids)) if !ids.ids.is_empty() => {
            // Match Python HTTP: selected IDs have their own limit, independent
            // of the numeric top-logprobs count and its max_logprobs cap.
            (None, Some(ids.ids.clone()))
        }
        _ => (Some(0), None),
    }
}

/// Convert a proto structured-output constraint; `None` and
/// `json_object = false` mean unconstrained.
pub(super) fn structured_output_from_proto(
    structured_output: Option<&pb::StructuredOutput>,
) -> Result<Option<StructuredOutputsParams>, Status> {
    use pb::structured_output::Kind;

    let Some(kind) = structured_output.and_then(|output| output.kind.as_ref()) else {
        return Ok(None);
    };
    let params = match kind {
        Kind::Json(schema) => {
            let json: serde_json::Value = serde_json::from_str(schema)
                .map_err(|e| Status::invalid_argument(format!("invalid json schema: {e}")))?;
            StructuredOutputsParams::json(json)
        }
        Kind::Regex(regex) => StructuredOutputsParams::regex(regex.clone()),
        Kind::Choice(choices) => StructuredOutputsParams::choice(choices.choices.clone()),
        Kind::Grammar(grammar) => StructuredOutputsParams::grammar(grammar.clone()),
        Kind::JsonObject(true) => StructuredOutputsParams::json_object(),
        Kind::JsonObject(false) => return Ok(None),
        Kind::StructuralTag(tag) => StructuredOutputsParams::structural_tag(tag.clone()),
    };
    Ok(Some(params))
}

/// Lift the legacy inline `DecodingParameters` constraint into the shared
/// `StructuredOutput` message.
fn legacy_structured_output(
    legacy: &pb::decoding_parameters::LegacyStructuredOutput,
) -> pb::StructuredOutput {
    use pb::decoding_parameters::LegacyStructuredOutput as Legacy;
    use pb::structured_output::Kind;

    let kind = match legacy {
        Legacy::Json(schema) => Kind::Json(schema.clone()),
        Legacy::Regex(regex) => Kind::Regex(regex.clone()),
        Legacy::Choice(choices) => Kind::Choice(choices.clone()),
        Legacy::Grammar(grammar) => Kind::Grammar(grammar.clone()),
        Legacy::JsonObject(json_object) => Kind::JsonObject(*json_object),
        Legacy::StructuralTag(tag) => Kind::StructuralTag(tag.clone()),
    };
    pb::StructuredOutput { kind: Some(kind) }
}

// ========================================================================================
// Response conversion
// ========================================================================================

/// Convert a `DecodedTextEvent::Start` into the prompt info portion of a gRPC
/// response. `media` holds the prompt's media with only the CPU kwargs, built
/// when `opts.prompt_media` is set.
pub fn to_prompt_info(
    prompt_token_count: usize,
    prompt_token_ids: &[u32],
    prompt_logprobs: Option<&DecodedPromptLogprobs>,
    cache_usage: PromptCacheUsage,
    media: Vec<pb::MediaItem>,
    opts: &ResponseOpts,
) -> pb::PromptInfo {
    let token_ids = if opts.prompt_token_ids {
        prompt_token_ids.to_vec()
    } else {
        vec![]
    };

    let (logprobs, ranks, candidate_tokens) = match prompt_logprobs {
        Some(plp) if opts.prompt_logprobs => prompt_logprobs_to_proto(plp),
        _ => (vec![], vec![], vec![]),
    };

    pb::PromptInfo {
        num_prompt_tokens: prompt_token_count as u32,
        token_ids,
        logprobs,
        ranks,
        candidate_tokens,
        num_cached_tokens: Some(cache_usage.cached_token_count as u32),
        num_cache_creation_tokens: Some(cache_usage.cache_creation_token_count as u32),
        media,
    }
}

/// Convert a `DecodedTextEvent::TextDelta` into a gRPC `SequenceOutput`.
///
/// `sampling_mask` holds the whole request's rows, which only the terminal
/// output carries.
pub fn to_sequence_output(
    delta: &str,
    token_ids: &[u32],
    logprobs: Option<&DecodedLogprobs>,
    finished: Option<&Finished>,
    sampling_mask: Option<&SamplingMask>,
    opts: &ResponseOpts,
) -> Result<pb::SequenceOutput, Status> {
    let finish_info = finished.map(|f| to_finish_info(f, token_ids)).transpose()?;
    let (lp_values, rank_values, candidates) = match logprobs {
        Some(lp) if opts.output_logprobs => output_logprobs_to_proto(lp),
        _ => (vec![], vec![], vec![]),
    };

    let sampling_mask = sampling_mask
        .map(|mask| mask.rows.iter().map(|row| pb::TokenIds { ids: row.clone() }).collect())
        .unwrap_or_default();

    Ok(pb::SequenceOutput {
        index: 0, // TODO: multi-sequence (n > 1) not supported
        text: if opts.output_text {
            delta.to_string()
        } else {
            String::new()
        },
        num_tokens: token_ids.len() as u32,
        token_ids: if opts.output_token_ids {
            token_ids.to_vec()
        } else {
            vec![]
        },
        logprobs: lp_values,
        ranks: rank_values,
        candidate_tokens: candidates,
        finish_info,
        sampling_mask,
    })
}

fn to_finish_info(finished: &Finished, token_ids: &[u32]) -> Result<pb::FinishInfo, Status> {
    use pb::finish_info::{FinishReason as PbFinishReason, StopReason as PbStopReason};

    let finish_reason = match &finished.finish_reason {
        FinishReason::Stop(_) => PbFinishReason::Stop,
        FinishReason::Repetition(_) => PbFinishReason::Repetition,
        FinishReason::Length => PbFinishReason::Length,
        FinishReason::Error(error) => return Err(engine_error_to_status(error.as_deref())),
        FinishReason::Abort => PbFinishReason::Aborted,
    };
    let stop_reason = match finished.finish_reason.as_stop_reason() {
        Some(StopReason::TokenId(id)) => Some(PbStopReason::StopTokenId(*id)),
        Some(StopReason::Text(s)) => Some(PbStopReason::StopString(s.clone())),
        // EOS-driven stop: engine-core matched the primary EOS token id but did not
        // echo it back as a `stop_reason`. The matched token is, by construction, the
        // last token of the terminal output batch (see vllm's `check_stop` in
        // vllm/v1/core/sched/utils.py), so we recover it from there.
        None if finish_reason == PbFinishReason::Stop => {
            token_ids.last().copied().map(PbStopReason::EosTokenId)
        }
        None => None,
    };

    Ok(pb::FinishInfo {
        num_output_tokens: finished.usage.output_token_count as u32,
        finish_reason: finish_reason as i32,
        stop_reason,
        kv_transfer_params: finished.kv_transfer_params.as_deref().and_then(json_to_proto_struct),
        ec_transfer_params: finished.ec_transfer_params.as_deref().and_then(json_to_proto_struct),
        kv_transfer_params_json: finished.kv_transfer_params.as_deref().and_then(json_object_text),
        ec_transfer_params_json: finished.ec_transfer_params.as_deref().and_then(json_object_text),
        num_cached_tokens: Some(finished.usage.prompt_cache_usage.cached_token_count as u32),
        weight_versions: finished.weight_versions.as_ref().map(|spans| pb::WeightVersionSpans {
            spans: spans
                .iter()
                .map(|span| pb::WeightVersionSpan {
                    version: span.version.to_string(),
                    start: span.start as u32,
                    end: span.end as u32,
                })
                .collect(),
        }),
    })
}

// ========================================================================================
// Logprobs helpers
// ========================================================================================

/// Convert output logprobs to the flat proto representation.
///
/// Returns (logprob_values, ranks, candidate_tokens) — all parallel arrays
/// indexed by position.
fn output_logprobs_to_proto(
    lp: &DecodedLogprobs,
) -> (Vec<f32>, Vec<u32>, Vec<pb::CandidateTokenInfo>) {
    positions_to_proto(&lp.positions)
}

/// Convert prompt logprobs to the flat proto representation.
fn prompt_logprobs_to_proto(
    plp: &DecodedPromptLogprobs,
) -> (Vec<f32>, Vec<u32>, Vec<pb::CandidateTokenInfo>) {
    // The proto PromptInfo has flat parallel arrays covering all prompt positions.
    // DecodedPromptLogprobs has first_token separately + scored_positions for the
    // rest. The first prompt position has no scores, so we emit zeros for it.
    let (mut logprobs, mut ranks, mut candidates) = positions_to_proto(&plp.scored_positions);
    logprobs.insert(0, 0.0);
    ranks.insert(0, 0);
    candidates.insert(0, pb::CandidateTokenInfo { tokens: vec![] });
    (logprobs, ranks, candidates)
}

/// Shared helper: convert a slice of decoded position logprobs to flat proto
/// arrays.
fn positions_to_proto(
    positions: &[vllm_text::DecodedPositionLogprobs],
) -> (Vec<f32>, Vec<u32>, Vec<pb::CandidateTokenInfo>) {
    let mut logprobs = Vec::with_capacity(positions.len());
    let mut ranks = Vec::with_capacity(positions.len());
    let mut candidates = Vec::with_capacity(positions.len());

    for pos in positions {
        // First entry is the sampled/scored token.
        if let Some(first) = pos.entries.first() {
            logprobs.push(first.logprob);
            ranks.push(first.rank);
        }

        // Extra candidates beyond the first.
        let entries = pos.entries.iter().skip(1);
        candidates.push(pb::CandidateTokenInfo {
            tokens: entries
                .map(|e| pb::candidate_token_info::TokenInfo {
                    id: e.token_id,
                    logprob: e.logprob,
                    rank: e.rank,
                })
                .collect(),
        });
    }

    (logprobs, ranks, candidates)
}

// ========================================================================================
// JSON object fields (serde_json::Value ↔ prost_types::Struct or JSON text)
// ========================================================================================

/// Convert the JSON object oneof `<field>_encoding` of a message, sent as the
/// `Struct` `<field>` (to be deprecated) or as the JSON text `<field>_json`,
/// into `Result<Option<T>, Status>`. `module` is the message's prost module.
macro_rules! json_object {
    ($message:expr, $module:ident :: $field:ident) => {
        paste::paste! {
            match $message.[<$field _encoding>].as_ref() {
                None => Ok(None),
                Some($crate::grpc::pb::$module::[<$field:camel Encoding>]::[<$field:camel>](s)) => {
                    Ok(Some($crate::grpc::convert::proto_struct_entries(s)))
                }
                Some($crate::grpc::pb::$module::[<$field:camel Encoding>]::[<$field:camel Json>](json)) => {
                    $crate::grpc::convert::parse_json_object(concat!(stringify!($field), "_json"), json)
                        .map(Some)
                }
            }
        }
    };
}
pub(super) use json_object;

/// Parse a JSON object field sent as text, such as `payload_json`.
pub(super) fn parse_json_object<T: DeserializeOwned>(field: &str, json: &str) -> Result<T, Status> {
    serde_json::from_str(json).map_err(|error| {
        Status::invalid_argument(format!("invalid {field}: {}", error.as_report()))
    })
}

/// Render a JSON object as text for a `*_json` response field. Non-objects
/// are left out, as [`json_to_proto_struct`] does.
pub(super) fn json_object_text(value: &serde_json::Value) -> Option<String> {
    value.is_object().then(|| value.to_string())
}

/// Entries of a JSON object field sent as a `Struct`.
pub(super) fn proto_struct_entries<T: FromIterator<(String, serde_json::Value)>>(
    s: &prost_types::Struct,
) -> T {
    s.fields.iter().map(|(k, v)| (k.clone(), proto_value_to_json(v))).collect()
}

/// Largest integer exactly representable as `f64` (2^53 - 1). Integral
/// numbers within this bound are emitted as JSON integers so consumers
/// expecting ints (e.g. `image_grid_thw`) don't see `16.0`.
const MAX_SAFE_INTEGER_F64: f64 = ((1u64 << 53) - 1) as f64;

pub(super) fn proto_struct_to_json(s: &prost_types::Struct) -> serde_json::Value {
    serde_json::Value::Object(proto_struct_entries(s))
}

pub(super) fn proto_value_to_json(v: &prost_types::Value) -> serde_json::Value {
    use prost_types::value::Kind;
    match v.kind.as_ref() {
        None | Some(Kind::NullValue(_)) => serde_json::Value::Null,
        Some(Kind::BoolValue(b)) => serde_json::Value::Bool(*b),
        Some(Kind::NumberValue(n)) if n.fract() == 0.0 && n.abs() <= MAX_SAFE_INTEGER_F64 => {
            serde_json::Value::Number(serde_json::Number::from(*n as i64))
        }
        Some(Kind::NumberValue(n)) => serde_json::json!(*n),
        Some(Kind::StringValue(s)) => serde_json::Value::String(s.clone()),
        Some(Kind::ListValue(list)) => {
            serde_json::Value::Array(list.values.iter().map(proto_value_to_json).collect())
        }
        Some(Kind::StructValue(s)) => proto_struct_to_json(s),
    }
}

pub(super) fn json_to_proto_struct(value: &serde_json::Value) -> Option<prost_types::Struct> {
    match value {
        serde_json::Value::Object(map) => Some(prost_types::Struct {
            fields: map.iter().map(|(k, v)| (k.clone(), json_to_proto_value(v))).collect(),
        }),
        _ => None,
    }
}

fn json_to_proto_value(v: &serde_json::Value) -> prost_types::Value {
    use prost_types::value::Kind;
    let kind = match v {
        serde_json::Value::Null => Kind::NullValue(0),
        serde_json::Value::Bool(b) => Kind::BoolValue(*b),
        serde_json::Value::Number(n) => Kind::NumberValue(n.as_f64().unwrap_or(0.0)),
        serde_json::Value::String(s) => Kind::StringValue(s.clone()),
        serde_json::Value::Array(arr) => Kind::ListValue(prost_types::ListValue {
            values: arr.iter().map(json_to_proto_value).collect(),
        }),
        serde_json::Value::Object(map) => Kind::StructValue(prost_types::Struct {
            fields: map.iter().map(|(k, v)| (k.clone(), json_to_proto_value(v))).collect(),
        }),
    };
    prost_types::Value { kind: Some(kind) }
}

// ========================================================================================
// Options extracted from the request for response building
// ========================================================================================

/// Response-shaping options extracted from the proto `ResponseOptions`.
#[derive(Default)]
pub struct ResponseOpts {
    pub prompt_token_ids: bool,
    pub prompt_logprobs: bool,
    pub prompt_media: bool,
    pub output_text: bool,
    pub output_token_ids: bool,
    pub output_logprobs: bool,
}

impl ResponseOpts {
    pub fn from_proto(r: Option<&pb::ResponseOptions>) -> Self {
        match r {
            Some(r) => Self {
                prompt_token_ids: r.prompt_token_ids,
                prompt_logprobs: r.prompt_logprobs,
                prompt_media: r.prompt_media,
                output_text: r.output_text.unwrap_or(true),
                output_token_ids: r.output_token_ids,
                output_logprobs: r.output_logprobs,
            },
            None => Self {
                output_text: true,
                ..Default::default()
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use prost::Message as _;
    use vllm_engine_core_client::protocol::dtype::{ModelDtype, TensorDtype};
    use vllm_engine_core_client::protocol::handshake::EngineCoreReadyResponse;
    use vllm_engine_core_client::protocol::output::{RequestError, StopReason};
    use vllm_engine_core_client::protocol::sampling_mask::SamplingMask;
    use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputBackend;
    use vllm_engine_core_client::protocol::tensor::WireTensor;
    use vllm_llm::PromptEmbeds;
    use vllm_text::{
        FinishReason, Finished, Prompt, SamplingHints, SamplingLimits, TextRequest,
        lower_sampling_params,
    };
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::pb::finish_info::{FinishReason as PbFinishReason, StopReason as PbStopReason};
    use super::{
        MAX_PROMPT_EMBEDS_BYTES, ResponseOpts, json_to_proto_struct, pb, prompt_embeds_from_proto,
        to_finish_info, to_sequence_output, to_text_request,
    };
    use crate::model_names::ServedModelNames;

    fn served() -> ServedModelNames {
        ServedModelNames::new(vec!["test-model".to_string()])
    }

    #[test]
    fn prompt_embeds_info_counts_positions_without_token_ids() {
        let info = super::to_prompt_info(
            3,
            &[],
            None,
            Default::default(),
            vec![],
            &Default::default(),
        );
        assert_eq!(info.num_prompt_tokens, 3);
        assert!(info.token_ids.is_empty());
    }

    fn base_request() -> pb::GenerateRequest {
        pb::GenerateRequest {
            request_id: "req".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("hi".to_string())),
            ..Default::default()
        }
    }

    #[test]
    fn grpc_extra_args_merge_with_dedicated_transfer_params() {
        use pb::kv_cache_parameters::EcTransferParamsEncoding::EcTransferParamsJson;
        use pb::kv_cache_parameters::KvTransferParamsEncoding::KvTransferParamsJson;
        use serde_json::json;

        let extra = json!({
            "custom": {"values": [true, null, 3.5]},
            "kv_transfer_params": {"do_remote_prefill": true},
            "ec_transfer_params": {"do_remote_encode": false}
        });
        for (kv, expected) in [
            (None, extra.clone()),
            (
                Some(pb::KvCacheParameters {
                    kv_transfer_params_encoding: Some(KvTransferParamsJson(
                        json!({"do_remote_decode": true}).to_string(),
                    )),
                    ec_transfer_params_encoding: Some(EcTransferParamsJson(
                        json!({"do_remote_encode": true}).to_string(),
                    )),
                    ..Default::default()
                }),
                json!({
                    "custom": extra["custom"],
                    "kv_transfer_params": {"do_remote_decode": true},
                    "ec_transfer_params": {"do_remote_encode": true}
                }),
            ),
        ] {
            let request = pb::GenerateRequest {
                extra_args_json: Some(extra.to_string()),
                kv,
                ..base_request()
            };
            let text = to_text_request(request, false, &served(), &[]).unwrap();
            assert_eq!(
                serde_json::to_value(text.sampling_params.vllm_xargs).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn grpc_rejects_zero_stream_interval() {
        for stream in [false, true] {
            let request = pb::GenerateRequest {
                stream_interval: Some(0),
                ..base_request()
            };
            let status = to_text_request(request, stream, &served(), &[]).unwrap_err();
            assert_eq!(status.code(), tonic::Code::InvalidArgument);
            assert!(status.message().contains("stream_interval"));
        }
    }

    #[test]
    fn grpc_bad_words_token_ids_survive_protobuf_conversion_and_lowering() {
        let request = pb::GenerateRequest {
            decoding: Some(pb::DecodingParameters {
                bad_words_token_ids: vec![
                    pb::TokenIds { ids: vec![5] },
                    pb::TokenIds { ids: vec![7, 11] },
                ],
                ..Default::default()
            }),
            ..base_request()
        };
        let encoded = request.encode_to_vec();
        for stream in [false, true] {
            let decoded = pb::GenerateRequest::decode(encoded.as_slice()).unwrap();
            let text = to_text_request(decoded, stream, &served(), &[]).unwrap();
            let engine = vllm_text::lower_text_request(
                TextRequest {
                    prompt: Prompt::TokenIds(vec![1]),
                    ..text
                },
                SamplingHints::default(),
                SamplingLimits {
                    max_model_len: 256,
                    max_logprobs: 20,
                    model_vocab_size: 512,
                    tokenizer_vocab_size: 512,
                },
                StructuredOutputBackend::Xgrammar,
                &TestTokenizer::new(),
            )
            .unwrap()
            .generate_request;
            let params = engine.sampling_params;
            assert_eq!(params.bad_words_token_ids, Some(vec![vec![5], vec![7, 11]]));
        }
    }

    /// An omitted `skip_special_tokens` takes the generation-config default, as
    /// on the HTTP routes; an explicit value wins.
    #[test]
    fn grpc_skip_special_tokens_defaults_to_generation_config() {
        let mut resolved = Vec::new();
        for skip_special_tokens in [None, Some(true)] {
            let request = pb::GenerateRequest {
                response: Some(pb::ResponseOptions {
                    skip_special_tokens,
                    ..Default::default()
                }),
                ..base_request()
            };
            let text = to_text_request(request, false, &served(), &[]).unwrap();
            let prepared = vllm_text::lower_text_request(
                TextRequest {
                    prompt: Prompt::TokenIds(vec![1]),
                    ..text
                },
                SamplingHints {
                    default_skip_special_tokens: Some(false),
                    ..Default::default()
                },
                SamplingLimits {
                    max_model_len: 256,
                    max_logprobs: 20,
                    model_vocab_size: 512,
                    tokenizer_vocab_size: 512,
                },
                StructuredOutputBackend::Xgrammar,
                &TestTokenizer::new(),
            )
            .unwrap();
            resolved.push(prepared.text_request.decode_options.skip_special_tokens);
        }
        assert_eq!(resolved, [Some(false), Some(true)]);
    }

    /// A penalty sent as zero is the caller's value, and one left out takes the
    /// generation-config default; the wire tells the two apart.
    #[test]
    fn grpc_zero_penalty_overrides_the_default_only_for_the_field_sent() {
        let request = pb::GenerateRequest {
            decoding: Some(pb::DecodingParameters {
                presence_penalty: Some(0.0),
                ..Default::default()
            }),
            ..base_request()
        };
        let decoded = pb::GenerateRequest::decode(request.encode_to_vec().as_slice()).unwrap();
        let text = to_text_request(decoded, false, &served(), &[]).unwrap();
        let params = vllm_text::lower_text_request(
            TextRequest {
                prompt: Prompt::TokenIds(vec![1]),
                ..text
            },
            SamplingHints {
                default_presence_penalty: Some(1.5),
                default_frequency_penalty: Some(0.5),
                ..Default::default()
            },
            SamplingLimits {
                max_model_len: 256,
                max_logprobs: 20,
                model_vocab_size: 512,
                tokenizer_vocab_size: 512,
            },
            StructuredOutputBackend::Xgrammar,
            &TestTokenizer::new(),
        )
        .unwrap()
        .generate_request
        .sampling_params;

        assert_eq!(
            (params.presence_penalty, params.frequency_penalty),
            (0.0, 0.5)
        );
    }

    /// An explicit zero is not "no penalty": the HTTP path lowers it as an
    /// explicit value and rejects it as out of range, so gRPC must too instead
    /// of inheriting the model default.
    #[test]
    fn grpc_zero_repetition_penalty_is_rejected_like_http() {
        let request = pb::GenerateRequest {
            decoding: Some(pb::DecodingParameters {
                repetition_penalty: Some(0.0),
                ..Default::default()
            }),
            ..base_request()
        };
        let decoded = pb::GenerateRequest::decode(request.encode_to_vec().as_slice()).unwrap();
        let text = to_text_request(decoded, false, &served(), &[]).unwrap();
        let result = vllm_text::lower_text_request(
            TextRequest {
                prompt: Prompt::TokenIds(vec![1]),
                ..text
            },
            SamplingHints {
                default_repetition_penalty: Some(1.5),
                ..Default::default()
            },
            SamplingLimits {
                max_model_len: 256,
                max_logprobs: 20,
                model_vocab_size: 512,
                tokenizer_vocab_size: 512,
            },
            StructuredOutputBackend::Xgrammar,
            &TestTokenizer::new(),
        );
        assert!(
            result.is_err(),
            "an explicit zero repetition_penalty must be rejected, not replaced by the default"
        );
    }

    /// Clients built before `decoding.structured_output` still set the legacy
    /// inline fields, which must keep constraining generation; setting both is
    /// ambiguous and rejected.
    #[test]
    fn grpc_legacy_structured_output_fields_still_constrain() {
        use pb::decoding_parameters::LegacyStructuredOutput as Legacy;
        use pb::structured_output::{Kind, StringChoices};

        let schema = r#"{"type":"object"}"#;
        let request = |decoding| pb::GenerateRequest {
            decoding: Some(decoding),
            ..base_request()
        };
        let constraint = |decoding| {
            let encoded = request(decoding).encode_to_vec();
            let decoded = pb::GenerateRequest::decode(encoded.as_slice()).unwrap();
            to_text_request(decoded, false, &served(), &[])
                .map(|text| text.sampling_params.structured_outputs)
        };
        for (legacy, kind) in [
            (
                Legacy::Json(schema.to_string()),
                Kind::Json(schema.to_string()),
            ),
            (
                Legacy::Regex("a+".to_string()),
                Kind::Regex("a+".to_string()),
            ),
            (
                Legacy::Choice(StringChoices {
                    choices: vec!["yes".to_string(), "no".to_string()],
                }),
                Kind::Choice(StringChoices {
                    choices: vec!["yes".to_string(), "no".to_string()],
                }),
            ),
            (Legacy::JsonObject(true), Kind::JsonObject(true)),
        ] {
            let from_legacy = constraint(pb::DecodingParameters {
                legacy_structured_output: Some(legacy.clone()),
                ..Default::default()
            })
            .unwrap();
            let from_current = constraint(pb::DecodingParameters {
                structured_output: Some(pb::StructuredOutput {
                    kind: Some(kind.clone()),
                }),
                ..Default::default()
            })
            .unwrap();
            assert!(from_legacy.is_some(), "{legacy:?}");
            assert_eq!(from_legacy, from_current, "{legacy:?}");

            let error = constraint(pb::DecodingParameters {
                legacy_structured_output: Some(legacy),
                structured_output: Some(pb::StructuredOutput { kind: Some(kind) }),
                ..Default::default()
            })
            .unwrap_err();
            assert_eq!(error.code(), tonic::Code::InvalidArgument);
        }
    }

    #[test]
    fn grpc_reasoning_controls_reach_engine_request_with_presence_intact() {
        use pb::engine_reasoning_gate::ChatTemplateKwargsEncoding;

        let chat_template_kwargs =
            serde_json::json!({"enable_thinking": false, "reasoning_effort": "high"});
        for (gate, budget) in [
            (None, None),
            (
                Some(pb::EngineReasoningGate {
                    reasoning_ended: Some(false),
                    chat_template_kwargs_encoding: json_to_proto_struct(&chat_template_kwargs)
                        .map(ChatTemplateKwargsEncoding::ChatTemplateKwargs),
                }),
                Some(0),
            ),
            (
                Some(pb::EngineReasoningGate {
                    reasoning_ended: Some(false),
                    chat_template_kwargs_encoding: Some(
                        ChatTemplateKwargsEncoding::ChatTemplateKwargsJson(
                            chat_template_kwargs.to_string(),
                        ),
                    ),
                }),
                Some(0),
            ),
            (
                Some(pb::EngineReasoningGate {
                    reasoning_ended: Some(true),
                    chat_template_kwargs_encoding: None,
                }),
                Some(128),
            ),
            (Some(pb::EngineReasoningGate::default()), Some(-1)),
        ] {
            let expected = (
                serde_json::json!({
                    "chat_template_kwargs": gate
                        .as_ref()
                        .and_then(|gate| gate.chat_template_kwargs_encoding.as_ref())
                        .map_or_else(|| serde_json::json!({}), |_| chat_template_kwargs.clone()),
                }),
                gate.as_ref().and_then(|gate| gate.reasoning_ended),
                budget.filter(|v| *v >= 0).map(|v| v as u64),
            );
            let request = pb::GenerateRequest {
                engine_reasoning_gate: gate,
                stopping: Some(pb::StoppingCriteria {
                    thinking_token_budget: budget,
                    ..Default::default()
                }),
                ..base_request()
            };
            let encoded = request.encode_to_vec();
            for stream in [false, true] {
                let request = pb::GenerateRequest::decode(encoded.as_slice()).unwrap();
                let text = to_text_request(request, stream, &served(), &[])
                    .expect("reasoning controls accepted");
                let engine = vllm_text::lower_text_request(
                    TextRequest {
                        prompt: Prompt::TokenIds(vec![1]),
                        ..text
                    },
                    SamplingHints::default(),
                    SamplingLimits {
                        max_model_len: 256,
                        max_logprobs: 20,
                        model_vocab_size: 512,
                        tokenizer_vocab_size: 512,
                    },
                    StructuredOutputBackend::Xgrammar,
                    &TestTokenizer::new(),
                )
                .expect("reasoning controls lower to engine")
                .generate_request;
                assert_eq!(
                    (
                        serde_json::to_value(engine.reasoning_parser_kwargs).unwrap(),
                        engine.reasoning_ended,
                        engine.sampling_params.thinking_token_budget,
                    ),
                    expected,
                );
            }
        }
    }

    #[test]
    fn watermarking_defaults_and_opt_out_survive_protobuf_conversion() {
        for watermarking in [None, Some(true), Some(false)] {
            let request = pb::GenerateRequest {
                watermarking,
                ..base_request()
            };
            let encoded = request.encode_to_vec();
            for stream in [false, true] {
                let decoded = pb::GenerateRequest::decode(encoded.as_slice()).unwrap();
                let text =
                    to_text_request(decoded, stream, &served(), &[]).expect("convert request");
                assert_eq!(text.sampling_params.watermarking, watermarking);
            }
        }
    }

    #[test]
    fn temperature_propagates_from_top_level_request_field() {
        let req = pb::GenerateRequest {
            temperature: Some(0.7),
            ..base_request()
        };
        let text = to_text_request(req, false, &served(), &[]).expect("convert ok");
        assert_eq!(text.sampling_params.temperature, Some(0.7));
    }

    #[test]
    fn kv_hints_propagate_from_top_level_request_field() {
        let req = pb::GenerateRequest {
            kv_hints: Some(pb::KvHintsEnvelope {
                protocol_version: "0.1".to_string(),
                message_id: "msg-1".to_string(),
                actions: vec![pb::KvHintAction {
                    action_id: "action-1".to_string(),
                    action_type: "example.action".to_string(),
                    action_version: "1.0".to_string(),
                    payload_encoding: json_to_proto_struct(&serde_json::json!({"source": "g2"}))
                        .map(pb::kv_hint_action::PayloadEncoding::Payload),
                }],
            }),
            ..base_request()
        };

        let text = to_text_request(req, false, &served(), &[]).expect("convert ok");
        let hints = text.kv_hints.expect("kv hints");
        assert_eq!(hints.protocol_version, "0.1");
        assert_eq!(hints.message_id, "msg-1");
        assert_eq!(hints.actions[0].action_id, "action-1");
        assert_eq!(hints.actions[0].action_type, "example.action");
        assert_eq!(hints.actions[0].action_version, "1.0");
        assert_eq!(
            hints.actions[0].payload.get("source"),
            Some(&serde_json::json!("g2"))
        );
    }

    fn kv_hint_request(
        payload_encoding: pb::kv_hint_action::PayloadEncoding,
    ) -> pb::GenerateRequest {
        pb::GenerateRequest {
            kv_hints: Some(pb::KvHintsEnvelope {
                protocol_version: "0.1".to_string(),
                message_id: "msg-1".to_string(),
                actions: vec![pb::KvHintAction {
                    action_id: "fetch-0".to_string(),
                    action_type: "kv.fetch".to_string(),
                    action_version: "1.0".to_string(),
                    payload_encoding: Some(payload_encoding),
                }],
            }),
            ..base_request()
        }
    }

    #[test]
    fn json_object_fields_keep_exact_numbers() {
        use pb::kv_cache_parameters::{EcTransferParamsEncoding, KvTransferParamsEncoding};
        use pb::kv_hint_action::PayloadEncoding;

        // A `Struct` would turn these into doubles: 64-bit hashes lose bits
        // and `1.0` comes back as `1`.
        let object = serde_json::json!({
            "block_hashes": [0, (1u64 << 53) + 1, u64::MAX],
            "offset": -9_007_199_254_740_993i64,
            "scale": 1.0,
        });
        let req = pb::GenerateRequest {
            kv: Some(pb::KvCacheParameters {
                kv_transfer_params_encoding: Some(KvTransferParamsEncoding::KvTransferParamsJson(
                    object.to_string(),
                )),
                ec_transfer_params_encoding: Some(EcTransferParamsEncoding::EcTransferParamsJson(
                    object.to_string(),
                )),
                ..Default::default()
            }),
            ..kv_hint_request(PayloadEncoding::PayloadJson(object.to_string()))
        };

        let text = to_text_request(req, false, &served(), &[]).expect("convert ok");
        let payload = &text.kv_hints.expect("kv hints").actions[0].payload;
        assert_eq!(serde_json::json!(payload), object);
        let xargs = text.sampling_params.vllm_xargs.expect("vllm_xargs");
        assert_eq!(xargs["kv_transfer_params"], object);
        assert_eq!(xargs["ec_transfer_params"], object);
    }

    #[test]
    fn json_object_fields_reject_invalid_json_and_non_objects() {
        use pb::kv_hint_action::PayloadEncoding;

        for json in ["", "{", "[1]", "null"] {
            for req in [
                kv_hint_request(PayloadEncoding::PayloadJson(json.to_string())),
                pb::GenerateRequest {
                    extra_args_json: Some(json.to_string()),
                    ..base_request()
                },
            ] {
                let err = to_text_request(req, false, &served(), &[]).expect_err(json);
                assert_eq!(err.code(), tonic::Code::InvalidArgument, "{json:?}");
            }
        }
    }

    #[test]
    fn absent_seed_is_none() {
        let req = pb::GenerateRequest {
            sampling: Some(pb::RandomSampling {
                seed: None,
                ..Default::default()
            }),
            ..base_request()
        };
        let text = to_text_request(req, false, &served(), &[]).expect("convert ok");
        assert_eq!(text.sampling_params.seed, None);
    }

    #[test]
    fn zero_seed_is_valid() {
        let req = pb::GenerateRequest {
            sampling: Some(pb::RandomSampling {
                seed: Some(0),
                ..Default::default()
            }),
            ..base_request()
        };
        let text = to_text_request(req, false, &served(), &[]).expect("convert ok");
        assert_eq!(text.sampling_params.seed, Some(0));
    }

    #[test]
    fn output_logprob_selectors_survive_request_lowering() {
        use pb::candidate_tokens::Select;

        let selected_ids: Vec<u32> = (100..121).collect();
        let cases = [
            (
                Some(Select::TokenIds(pb::TokenIds {
                    ids: selected_ids.clone(),
                })),
                None,
                Some(selected_ids),
            ),
            (
                Some(Select::TokenIds(pb::TokenIds {
                    ids: vec![198, 198],
                })),
                None,
                Some(vec![198, 198]),
            ),
            (
                Some(Select::TokenIds(pb::TokenIds { ids: vec![] })),
                Some(0),
                None,
            ),
            (None, Some(0), None),
            (Some(Select::TopN(0)), Some(0), None),
            (Some(Select::TopN(2)), Some(2), None),
        ];
        for (select, expected_count, expected_ids) in cases {
            let req = pb::GenerateRequest {
                response: Some(pb::ResponseOptions {
                    output_logprobs: true,
                    output_candidates: select.map(|select| pb::CandidateTokens {
                        select: Some(select),
                    }),
                    ..Default::default()
                }),
                ..base_request()
            };
            let text = to_text_request(req, false, &served(), &[]).expect("convert ok");
            let params = lower_sampling_params(
                text.sampling_params,
                SamplingHints::default(),
                SamplingLimits {
                    max_model_len: 32,
                    max_logprobs: 20,
                    model_vocab_size: 512,
                    tokenizer_vocab_size: 512,
                },
                StructuredOutputBackend::Xgrammar,
                1,
                &TestTokenizer::new(),
            )
            .expect("logprob selector should lower to an engine request");

            assert_eq!(
                (params.logprobs, params.logprob_token_ids),
                (expected_count, expected_ids)
            );
        }
    }

    #[test]
    fn grpc_sampling_preserves_explicit_values_and_model_defaults_through_lowering() {
        for ((top_k, top_p, min_p), expected) in [
            ((None, None, None), (8, 0.9, 0.2)),
            ((Some(0), Some(1.0), Some(0.0)), (0, 1.0, 0.0)),
            ((Some(50), Some(0.8), Some(0.1)), (50, 0.8, 0.1)),
        ] {
            let request = pb::GenerateRequest {
                temperature: Some(0.7),
                sampling: Some(pb::RandomSampling {
                    top_k,
                    top_p,
                    min_p,
                    ..Default::default()
                }),
                ..base_request()
            };
            let encoded = request.encode_to_vec();
            for stream in [false, true] {
                let decoded = pb::GenerateRequest::decode(encoded.as_slice()).unwrap();
                let text = to_text_request(decoded, stream, &served(), &[]).unwrap();
                let engine = vllm_text::lower_text_request(
                    TextRequest {
                        prompt: Prompt::TokenIds(vec![1]),
                        ..text
                    },
                    SamplingHints {
                        default_top_k: Some(8),
                        default_top_p: Some(0.9),
                        default_min_p: Some(0.2),
                        ..Default::default()
                    },
                    SamplingLimits {
                        max_model_len: 256,
                        max_logprobs: 20,
                        model_vocab_size: 512,
                        tokenizer_vocab_size: 512,
                    },
                    StructuredOutputBackend::Xgrammar,
                    &TestTokenizer::new(),
                )
                .unwrap()
                .generate_request;
                let params = engine.sampling_params;
                assert_eq!((params.top_k, params.top_p, params.min_p), expected);
            }
        }
    }

    #[test]
    fn bypass_prefix_cache_maps_to_skip_reading_prefix_cache() {
        let req = pb::GenerateRequest {
            kv: Some(pb::KvCacheParameters {
                bypass_prefix_cache: true,
                ..Default::default()
            }),
            ..base_request()
        };
        let text = to_text_request(req, false, &served(), &[]).expect("convert ok");
        assert_eq!(text.sampling_params.skip_reading_prefix_cache, Some(true));
    }

    #[test]
    fn bypass_prefix_cache_false_leaves_field_unset() {
        let req = pb::GenerateRequest {
            kv: Some(pb::KvCacheParameters {
                bypass_prefix_cache: false,
                ..Default::default()
            }),
            ..base_request()
        };
        let text = to_text_request(req, false, &served(), &[]).expect("convert ok");
        assert_eq!(text.sampling_params.skip_reading_prefix_cache, None);
        // Prompt conversion still succeeds and reaches the expected variant.
        assert_matches!(text.prompt, Prompt::Text(s) if s == "hi");
    }

    #[test]
    fn finish_info_sends_transfer_params_in_both_encodings() {
        let params = serde_json::json!({"remote_id": u64::MAX, "remote_block_ids": [[7]]});
        let fin = Finished {
            kv_transfer_params: Some(Box::new(params.clone())),
            ec_transfer_params: Some(Box::new(params.clone())),
            ..finished(FinishReason::Length)
        };

        let info = to_finish_info(&fin, &[]).expect("finish info");
        // Existing readers keep the lossy `Struct`; the JSON text is exact.
        assert_eq!(info.kv_transfer_params, json_to_proto_struct(&params));
        assert_eq!(info.ec_transfer_params, json_to_proto_struct(&params));
        assert_eq!(info.kv_transfer_params_json, Some(params.to_string()));
        assert_eq!(info.ec_transfer_params_json, Some(params.to_string()));
    }

    fn finished(reason: FinishReason) -> Finished {
        Finished {
            usage: vllm_llm::TokenUsage {
                prompt_token_count: 0,
                output_token_count: 0,
                prompt_cache_usage: Default::default(),
            },
            finish_reason: reason,
            kv_transfer_params: None,
            ec_transfer_params: None,
            spec_decode_metrics: None,
            weight_versions: None,
            routed_experts: None,
            aux_objects: None,
            timestamps: Default::default(),
        }
    }

    #[test]
    fn eos_stop_reports_last_output_token_as_eos_id() {
        let fin = finished(FinishReason::Stop(None));
        let token_ids = [1_u32, 2, 3, 151643];

        let info = to_finish_info(&fin, &token_ids).expect("finish info");

        assert_eq!(info.finish_reason, PbFinishReason::Stop as i32);
        assert_eq!(info.stop_reason, Some(PbStopReason::EosTokenId(151643)));
    }

    #[test]
    fn eos_stop_with_empty_token_ids_leaves_stop_reason_unset() {
        let fin = finished(FinishReason::Stop(None));

        let info = to_finish_info(&fin, &[]).expect("finish info");

        assert_eq!(info.finish_reason, PbFinishReason::Stop as i32);
        assert_eq!(info.stop_reason, None);
    }

    #[test]
    fn explicit_stop_token_id_is_preserved() {
        let fin = finished(FinishReason::Stop(Some(StopReason::TokenId(42))));
        // Terminal token list should be ignored when an explicit stop reason is
        // present.
        let info = to_finish_info(&fin, &[7, 42]).expect("finish info");

        assert_eq!(info.finish_reason, PbFinishReason::Stop as i32);
        assert_eq!(info.stop_reason, Some(PbStopReason::StopTokenId(42)));
    }

    #[test]
    fn explicit_stop_string_is_preserved() {
        let fin = finished(FinishReason::Stop(Some(StopReason::Text("</stop>".into()))));

        let info = to_finish_info(&fin, &[1, 2, 3]).expect("finish info");

        assert_eq!(info.finish_reason, PbFinishReason::Stop as i32);
        assert_eq!(
            info.stop_reason,
            Some(PbStopReason::StopString("</stop>".into()))
        );
    }

    #[test]
    fn length_finish_has_no_stop_reason() {
        let fin = finished(FinishReason::Length);

        let info = to_finish_info(&fin, &[1, 2, 3]).expect("finish info");

        assert_eq!(info.finish_reason, PbFinishReason::Length as i32);
        assert_eq!(info.stop_reason, None);
    }

    #[test]
    fn abort_finish_is_mapped_to_aborted() {
        let fin = finished(FinishReason::Abort);

        let info = to_finish_info(&fin, &[]).expect("finish info");

        assert_eq!(info.finish_reason, PbFinishReason::Aborted as i32);
        assert_eq!(info.stop_reason, None);
    }

    #[test]
    fn engine_errors_map_to_status_codes() {
        let error = RequestError {
            code: "engine_paused".to_string(),
            message: "Generation is paused.".to_string(),
            retryable: true,
        };
        let fin = finished(FinishReason::Error(Some(Box::new(error))));
        let status = to_finish_info(&fin, &[]).expect_err("retryable error");
        assert_eq!(status.code(), tonic::Code::Unavailable);

        let error = RequestError {
            code: RequestError::VALIDATION_ERROR.to_string(),
            message: "Invalid structured outputs: Grammar error: bad".to_string(),
            retryable: false,
        };
        let fin = finished(FinishReason::Error(Some(Box::new(error))));
        let status = to_finish_info(&fin, &[]).expect_err("invalid request");
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert_eq!(
            status.message(),
            "Invalid structured outputs: Grammar error: bad"
        );

        let fin = finished(FinishReason::Error(None));
        let status = to_finish_info(&fin, &[]).expect_err("internal error");
        assert_eq!(status.code(), tonic::Code::Internal);
    }

    #[test]
    fn to_sequence_output_threads_token_ids_into_eos_id() {
        let mut fin = finished(FinishReason::Stop(None));
        fin.usage.prompt_token_count = 8;
        fin.usage.prompt_cache_usage.cached_token_count = 5;
        let opts = ResponseOpts {
            output_text: true,
            output_token_ids: true,
            ..Default::default()
        };

        let out = to_sequence_output("hello", &[10, 20, 30], None, Some(&fin), None, &opts)
            .expect("sequence output");
        let out = pb::SequenceOutput::decode(out.encode_to_vec().as_slice()).unwrap();

        let finish = out.finish_info.expect("finish_info should be present");
        assert_eq!(finish.finish_reason, PbFinishReason::Stop as i32);
        assert_eq!(finish.stop_reason, Some(PbStopReason::EosTokenId(30)));
        assert_eq!(finish.num_cached_tokens, Some(5));
    }

    #[test]
    fn sequence_output_only_carries_sampling_mask_on_terminal_output() {
        let fin = finished(FinishReason::Length);
        let mask = SamplingMask {
            rows: vec![vec![1, 10], vec![2, 20]],
        };

        let terminal = to_sequence_output(
            "",
            &[10, 20],
            None,
            Some(&fin),
            Some(&mask),
            &ResponseOpts::default(),
        )
        .expect("terminal output");
        let intermediate = to_sequence_output("", &[9], None, None, None, &ResponseOpts::default())
            .expect("intermediate output");

        assert_eq!(
            terminal.sampling_mask,
            vec![
                pb::TokenIds { ids: vec![1, 10] },
                pb::TokenIds { ids: vec![2, 20] }
            ]
        );
        assert!(intermediate.sampling_mask.is_empty());
    }

    #[test]
    fn sampling_mask_uses_additive_proto_tag_ten() {
        let response = pb::SequenceOutput {
            sampling_mask: vec![pb::TokenIds { ids: vec![7, 8] }],
            ..Default::default()
        };

        assert_eq!(
            response.encode_to_vec(),
            vec![0x52, 0x04, 0x0a, 0x02, 0x07, 0x08]
        );
    }

    fn prompt_embeds_ready(width: Option<usize>) -> EngineCoreReadyResponse {
        EngineCoreReadyResponse {
            dtype: ModelDtype::BFloat16,
            prompt_embeds_size: width,
            max_model_len: 16,
            ..vllm_engine_core_client::mock_engine::default_ready_response()
        }
    }

    fn embeds_proto(rows: u64, hidden: u64, data: Vec<u8>) -> pb::PromptEmbeds {
        pb::PromptEmbeds {
            embeddings: Some(pb::Tensor {
                dtype: pb::TensorDtype::Bfloat16 as i32,
                shape: vec![rows, hidden],
                data,
            }),
            token_ids: Vec::new(),
            is_token_ids: Vec::new(),
        }
    }

    fn embeds_error(
        ready: &EngineCoreReadyResponse,
        proto: pb::PromptEmbeds,
        response: Option<&pb::ResponseOptions>,
    ) -> String {
        let error = prompt_embeds_from_proto(proto, &[ready], response).unwrap_err();
        assert_eq!(error.code(), tonic::Code::InvalidArgument);
        error.message().to_string()
    }

    #[test]
    fn prompt_embeds_pure_keeps_input_dtype_and_row_major_values() {
        for (proto_dtype, dtype, model_dtype) in [
            (
                pb::TensorDtype::Float32,
                TensorDtype::F32,
                ModelDtype::BFloat16,
            ),
            (
                pb::TensorDtype::Float16,
                TensorDtype::F16,
                ModelDtype::BFloat16,
            ),
            (
                pb::TensorDtype::Bfloat16,
                TensorDtype::Bf16,
                ModelDtype::Float32,
            ),
        ] {
            let ready = EngineCoreReadyResponse {
                dtype: model_dtype,
                ..prompt_embeds_ready(Some(4))
            };
            let size = dtype.element_size();
            let payload: Vec<u8> = (0..8 * size as u8).collect();
            let mut proto = embeds_proto(2, 4, payload.clone());
            proto.embeddings.as_mut().unwrap().dtype = proto_dtype as i32;

            let request = pb::GenerateRequest {
                prompt: Some(pb::generate_request::Prompt::PromptEmbeds(proto)),
                ..base_request()
            };
            let text = to_text_request(request, false, &served(), &[&ready]).unwrap();
            let Prompt::Embeddings(embeds) = text.prompt else {
                panic!("expected embedding prompt");
            };
            assert_eq!(embeds.num_tokens(), 2);
            assert_eq!(embeds.token_ids(), None);
            let mut expected = payload;
            if cfg!(target_endian = "big") {
                expected.chunks_exact_mut(size).for_each(|element| element.reverse());
            }
            assert_eq!(
                embeds,
                PromptEmbeds::pure(WireTensor::from_raw(dtype, vec![2, 4], expected)).unwrap()
            );
        }
    }

    #[test]
    fn prompt_embeds_mixed_zeroes_ids_at_embedding_rows() {
        let mut proto = embeds_proto(2, 4, vec![0; 16]);
        proto.token_ids = vec![11, u32::MAX];
        proto.is_token_ids = vec![true, false];

        let embeds =
            prompt_embeds_from_proto(proto, &[&prompt_embeds_ready(Some(4))], None).unwrap();

        assert_eq!(embeds.num_tokens(), 2);
        assert_eq!(embeds.token_ids(), Some(&[11, 0][..]));
    }

    #[test]
    fn prompt_embeds_rejects_invalid_requests() {
        let ready = prompt_embeds_ready(Some(4));
        let prompt_logprobs = pb::ResponseOptions {
            prompt_logprobs: true,
            ..Default::default()
        };
        let mut mask_len = embeds_proto(2, 4, vec![0; 16]);
        mask_len.token_ids = vec![1, 2];
        mask_len.is_token_ids = vec![false];
        let mut missing_mask = mask_len.clone();
        missing_mask.is_token_ids.clear();
        let mut missing_ids = mask_len.clone();
        missing_ids.token_ids.clear();
        missing_ids.is_token_ids = vec![true, false];
        let mut all_tokens = embeds_proto(2, 4, vec![0; 16]);
        all_tokens.token_ids = vec![1, 2];
        all_tokens.is_token_ids = vec![true, true];

        let cases = [
            (
                embeds_error(
                    &prompt_embeds_ready(None),
                    embeds_proto(2, 4, vec![0; 16]),
                    None,
                ),
                "--enable-prompt-embeds",
            ),
            (
                embeds_error(&ready, embeds_proto(2, 8, vec![0; 32]), None),
                "does not match",
            ),
            (
                embeds_error(&ready, embeds_proto(0, 4, Vec::new()), None),
                "nonzero",
            ),
            (
                embeds_error(
                    &prompt_embeds_ready(Some(4)),
                    embeds_proto(32, 4, vec![0; 256]),
                    None,
                ),
                "exceed the model context",
            ),
            (embeds_error(&ready, mask_len, None), "one entry per row"),
            (
                embeds_error(&ready, missing_mask, None),
                "one entry per row",
            ),
            (embeds_error(&ready, missing_ids, None), "one entry per row"),
            (
                embeds_error(&ready, all_tokens, None),
                "at least one embedding row",
            ),
            (
                embeds_error(
                    &ready,
                    embeds_proto(2, 4, vec![0; 16]),
                    Some(&prompt_logprobs),
                ),
                "prompt logprobs",
            ),
        ];
        for (message, expected) in cases {
            assert!(message.contains(expected), "{message:?} lacks {expected:?}");
        }
    }

    #[test]
    fn prompt_embeds_rejects_missing_tensor_invalid_dtype_and_rank() {
        let ready = prompt_embeds_ready(Some(4));
        let missing = embeds_error(&ready, pb::PromptEmbeds::default(), None);
        assert!(missing.contains("embeddings is required"), "{missing}");

        for dtype in [pb::TensorDtype::Unspecified as i32, i32::MAX] {
            let mut proto = embeds_proto(2, 4, vec![0; 16]);
            proto.embeddings.as_mut().unwrap().dtype = dtype;
            let message = embeds_error(&ready, proto, None);
            assert!(
                message.contains("unknown or unspecified tensor dtype"),
                "{message}"
            );
        }

        let mut proto = embeds_proto(2, 4, vec![0; 16]);
        proto.embeddings.as_mut().unwrap().shape.push(1);
        let message = embeds_error(&ready, proto, None);
        assert!(message.contains("rank-2"), "{message}");
    }

    #[test]
    fn prompt_embeds_rejects_short_data_for_each_dtype() {
        let ready = prompt_embeds_ready(Some(4));
        for (dtype, bytes) in [
            (pb::TensorDtype::Float32, 32),
            (pb::TensorDtype::Float16, 16),
            (pb::TensorDtype::Bfloat16, 16),
        ] {
            let mut proto = embeds_proto(2, 4, vec![0; bytes - 1]);
            proto.embeddings.as_mut().unwrap().dtype = dtype as i32;
            let message = embeds_error(&ready, proto, None);
            assert!(message.contains("byte length"), "{message}");
            assert!(message.contains(&format!("expected {bytes}")), "{message}");
        }
    }

    #[test]
    fn prompt_embeds_rejects_overflow_and_enforces_data_cap() {
        let ready = prompt_embeds_ready(Some(usize::MAX));
        let overflow = embeds_proto(2, usize::MAX as u64, Vec::new());
        let message = embeds_error(&ready, overflow, None);
        assert!(message.contains("overflows"), "{message}");

        let width = MAX_PROMPT_EMBEDS_BYTES / 2 + 1;
        let ready = prompt_embeds_ready(Some(width));
        let oversized = embeds_proto(1, width as u64, vec![0; width * 2]);
        let message = embeds_error(&ready, oversized, None);
        assert!(message.contains("tensor data exceeds 16 MiB"), "{message}");
    }
}
