// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Conversion between gRPC protobuf types and internal `vllm-text`
//! request/response types.

use std::num::NonZeroU32;

use tonic::Status;
use uuid::Uuid;
use vllm_engine_core_client::protocol::kv_hints::{KvHintAction, KvHintsEnvelope};
use vllm_engine_core_client::protocol::output::StopReason;
use vllm_engine_core_client::protocol::request::ReasoningParserKwargs;
use vllm_engine_core_client::protocol::sampling_mask::SamplingMask;
use vllm_engine_core_client::protocol::structured_outputs::{
    StructuredOutputConstraint, StructuredOutputsParams,
};
use vllm_text::{
    DecodedLogprobs, DecodedPromptLogprobs, FinishReason, Finished, Prompt, PromptTruncation,
    PromptTruncationLimit, SamplingParams, TextDecodeOptions, TextRequest, TruncationSide,
};

use super::pb;
use crate::model_names::ServedModelNames;

fn kv_hints_from_proto(hints: pb::KvHintsEnvelope) -> KvHintsEnvelope {
    KvHintsEnvelope {
        protocol_version: hints.protocol_version,
        message_id: hints.message_id,
        actions: hints
            .actions
            .into_iter()
            .map(|action| KvHintAction {
                action_id: action.action_id,
                action_type: action.action_type,
                action_version: action.action_version,
                payload: action
                    .payload
                    .map(|payload| {
                        payload
                            .fields
                            .into_iter()
                            .map(|(key, value)| (key, proto_value_to_json(&value)))
                            .collect()
                    })
                    .unwrap_or_default(),
            })
            .collect(),
    }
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
        None => return Err(Status::invalid_argument("prompt is required")),
    };

    let request_id = if req.request_id.is_empty() {
        Uuid::new_v4().to_string()
    } else {
        req.request_id
    };
    let session_id = req.session_id.filter(|s| !s.is_empty());
    let kv_hints = req.kv_hints.map(kv_hints_from_proto);
    let reasoning_gate = req.engine_reasoning_gate.unwrap_or_default();

    let sampling = req.sampling.as_ref();
    let decoding = req.decoding.as_ref();
    let stopping = req.stopping.as_ref();
    let response = req.response.as_ref();
    let kv = req.kv.as_ref();

    let mut sampling_params =
        build_sampling_params(req.temperature, sampling, decoding, stopping, response)?;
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
        if let Some(kv_struct) = kv.kv_transfer_params.as_ref() {
            let kv_json = proto_struct_to_json(kv_struct);
            let map = sampling_params.vllm_xargs.get_or_insert_with(Default::default);
            map.insert("kv_transfer_params".to_string(), kv_json);
        }
        if let Some(ec_struct) = kv.ec_transfer_params.as_ref() {
            let ec_json = proto_struct_to_json(ec_struct);
            let map = sampling_params.vllm_xargs.get_or_insert_with(Default::default);
            map.insert("ec_transfer_params".to_string(), ec_json);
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
        mm_features: None,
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
            chat_template_kwargs: reasoning_gate
                .chat_template_kwargs
                .map(|kwargs| {
                    kwargs.fields.iter().map(|(k, v)| (k.clone(), proto_value_to_json(v))).collect()
                })
                .unwrap_or_default(),
        },
        reasoning_ended: reasoning_gate.reasoning_ended,
        lora_request: None,
        arrival_time: None,
    })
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
        if d.repetition_penalty != 0.0 {
            params.repetition_penalty = Some(d.repetition_penalty);
        }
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

/// The inverse of [`structured_output_from_proto`]. Constraint options are
/// not carried: the engine reads them from its own config.
pub(super) fn structured_output_to_proto(params: &StructuredOutputsParams) -> pb::StructuredOutput {
    use pb::structured_output::{Kind, StringChoices};

    let kind = match &params.constraint {
        StructuredOutputConstraint::Json(serde_json::Value::String(schema)) => {
            Kind::Json(schema.clone())
        }
        StructuredOutputConstraint::Json(schema) => Kind::Json(schema.to_string()),
        StructuredOutputConstraint::Regex(regex) => Kind::Regex(regex.clone()),
        StructuredOutputConstraint::Choice(choices) => Kind::Choice(StringChoices {
            choices: choices.clone(),
        }),
        StructuredOutputConstraint::Grammar(grammar) => Kind::Grammar(grammar.clone()),
        StructuredOutputConstraint::JsonObject => Kind::JsonObject(true),
        StructuredOutputConstraint::StructuralTag(tag) => Kind::StructuralTag(tag.clone()),
    };
    pb::StructuredOutput { kind: Some(kind) }
}

/// The `vllm_xargs` keys with a `GenerateRequest` field. `session_id` is read
/// as the session ID when the request is lowered.
const CARRIED_XARGS: [&str; 3] = ["kv_transfer_params", "ec_transfer_params", "session_id"];

/// The `vllm_xargs` keys carried as an object; a null value is unset.
const TRANSFER_XARGS: [&str; 2] = ["kv_transfer_params", "ec_transfer_params"];

/// Reject, as unimplemented, the settings with no `GenerateRequest` field.
/// They are known from the request alone, so a caller can check them before
/// it renders the prompt or fetches media. A value that lowering treats as
/// unset, such as a disabled `repetition_detection`, is not a setting.
pub(super) fn check_generation_settings(sampling_params: &SamplingParams) -> Result<(), Status> {
    let params = sampling_params;
    for (key, value) in params.vllm_xargs.iter().flatten() {
        if TRANSFER_XARGS.contains(&key.as_str()) && !(value.is_object() || value.is_null()) {
            return Err(Status::invalid_argument(format!("{key} must be an object")));
        }
    }
    let mut unsupported = [
        (
            "repetition_detection",
            params
                .repetition_detection
                .as_ref()
                .is_some_and(|detection| !detection.is_disabled()),
        ),
        (
            "routed_experts_prompt_start",
            params.routed_experts_prompt_start.is_some_and(|start| start != 0),
        ),
    ]
    .into_iter()
    .filter(|(_, set)| *set)
    .map(|(name, _)| name.to_owned())
    .collect::<Vec<_>>();
    unsupported.extend(
        (params.vllm_xargs.iter().flatten())
            // The session ID is read from a string only.
            .filter(|(key, value)| {
                !CARRIED_XARGS.contains(&key.as_str())
                    || (key.as_str() == "session_id" && !value.is_string())
            })
            .map(|(key, _)| format!("vllm_xargs.{key}")),
    );
    if unsupported.is_empty() {
        return Ok(());
    }
    unsupported.sort();
    Err(Status::unimplemented(format!(
        "Inference.Generate does not support: {}",
        unsupported.join(", ")
    )))
}

/// The inverse of [`to_text_request`] for the generation settings: a
/// `GenerateRequest` with the returned fields lowers to the same sampling
/// params and decode options. `bad_words_token_ids` holds the bad words
/// already tokenized. A setting with no `GenerateRequest` field is rejected
/// as by [`check_generation_settings`].
pub(super) fn generation_to_proto(
    sampling_params: SamplingParams,
    decode_options: TextDecodeOptions,
    cache_salt: Option<String>,
    bad_words_token_ids: Option<Vec<Vec<u32>>>,
    structured_output: Option<pb::StructuredOutput>,
) -> Result<pb::GenerateRequest, Status> {
    check_generation_settings(&sampling_params)?;
    let SamplingParams {
        temperature,
        watermarking,
        top_p,
        top_k,
        seed,
        max_tokens,
        min_tokens,
        thinking_token_budget,
        logprobs,
        prompt_logprobs,
        // The OpenAI routes never set the prompt logprob selection.
        prompt_logprob_token_ids: _,
        prompt_logprob_start: _,
        min_p,
        frequency_penalty,
        presence_penalty,
        repetition_penalty,
        repetition_detection: _,
        stop_token_ids,
        ignore_eos,
        logit_bias,
        allowed_token_ids,
        bad_words: _,
        bad_words_token_ids: _,
        logprob_token_ids,
        structured_outputs: _,
        skip_reading_prefix_cache,
        routed_experts_prompt_start: _,
        vllm_xargs,
        stream_interval,
    } = sampling_params;
    let logprob_token_ids = logprob_token_ids.filter(|ids| !ids.is_empty());

    let mut kv_transfer_params = None;
    let mut ec_transfer_params = None;
    for (key, value) in vllm_xargs.into_iter().flatten() {
        let params = match key.as_str() {
            "kv_transfer_params" => &mut kv_transfer_params,
            "ec_transfer_params" => &mut ec_transfer_params,
            _ => continue,
        };
        // An object or null, as checked above.
        *params = json_to_proto_struct(&value);
    }

    let sampling = pb::RandomSampling {
        num_sequences: 0,
        top_k,
        top_p,
        min_p,
        seed,
    };
    let decoding = pb::DecodingParameters {
        presence_penalty,
        frequency_penalty,
        repetition_penalty: repetition_penalty.unwrap_or_default(),
        logit_bias: logit_bias.unwrap_or_default(),
        allowed_token_ids: allowed_token_ids.unwrap_or_default(),
        legacy_structured_output: None,
        bad_words_token_ids: (bad_words_token_ids.into_iter().flatten())
            .map(|ids| pb::TokenIds { ids })
            .collect(),
        structured_output,
    };
    let stopping = pb::StoppingCriteria {
        max_new_tokens: max_tokens.unwrap_or_default(),
        min_new_tokens: min_tokens.unwrap_or_default(),
        stop_token_ids: stop_token_ids.unwrap_or_default(),
        stop_strings: decode_options.stop_strings.unwrap_or_default(),
        include_stop_strings: decode_options.include_stop_str_in_output,
        ignore_eos,
        thinking_token_budget,
    };
    let response = pb::ResponseOptions {
        prompt_logprobs: prompt_logprobs.is_some(),
        prompt_candidates: prompt_logprobs.and_then(|count| candidates_to_proto(count, None)),
        output_text: (!decode_options.detokenize).then_some(false),
        output_logprobs: logprobs.is_some() || logprob_token_ids.is_some(),
        output_candidates: candidates_to_proto(logprobs.unwrap_or(0), logprob_token_ids),
        skip_special_tokens: decode_options.skip_special_tokens,
        ..Default::default()
    };
    let kv = pb::KvCacheParameters {
        bypass_prefix_cache: skip_reading_prefix_cache == Some(true),
        cache_salt: cache_salt.unwrap_or_default(),
        kv_transfer_params,
        ec_transfer_params,
    };

    fn set<T: Default + PartialEq>(message: T) -> Option<T> {
        (message != T::default()).then_some(message)
    }
    Ok(pb::GenerateRequest {
        temperature,
        sampling: set(sampling),
        decoding: set(decoding),
        stopping: set(stopping),
        response: set(response),
        kv: set(kv),
        watermarking,
        stream_interval: stream_interval.map(NonZeroU32::get),
        ..Default::default()
    })
}

/// The inverse of [`candidate_logprob_spec`].
fn candidates_to_proto(count: i32, token_ids: Option<Vec<u32>>) -> Option<pb::CandidateTokens> {
    use pb::candidate_tokens::Select;

    let select = match (token_ids, count) {
        (Some(ids), _) => Select::TokenIds(pb::TokenIds { ids }),
        (None, -1) => Select::All(true),
        (None, 0) => return None,
        (None, count) => Select::TopN(count as u32),
    };
    Some(pb::CandidateTokens {
        select: Some(select),
    })
}

// ========================================================================================
// Response conversion
// ========================================================================================

/// Convert a `DecodedTextEvent::Start` into the prompt info portion of a gRPC
/// response.
pub fn to_prompt_info(
    prompt_token_ids: &[u32],
    prompt_logprobs: Option<&DecodedPromptLogprobs>,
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
        num_prompt_tokens: prompt_token_ids.len() as u32,
        token_ids,
        logprobs,
        ranks,
        candidate_tokens,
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
    use pb::finish_info::FinishReason as PbFinishReason;

    let (finish_reason, stop_reason) = match &finished.finish_reason {
        FinishReason::Stop(reason) => {
            let sr = match reason {
                Some(StopReason::TokenId(id)) => {
                    Some(pb::finish_info::StopReason::StopTokenId(*id))
                }
                Some(StopReason::Text(s)) => {
                    Some(pb::finish_info::StopReason::StopString(s.clone()))
                }
                // EOS-driven stop: engine-core matched the primary EOS token id but did not
                // echo it back as a `stop_reason`. The matched token is, by construction, the
                // last token of the terminal output batch (see vllm's `check_stop` in
                // vllm/v1/core/sched/utils.py), so we recover it from there.
                None => token_ids.last().copied().map(pb::finish_info::StopReason::EosTokenId),
            };
            (PbFinishReason::Stop as i32, sr)
        }
        FinishReason::Length => (PbFinishReason::Length as i32, None),
        FinishReason::Error(Some(error)) if error.is_validation_error() => {
            return Err(Status::invalid_argument(error.message.clone()));
        }
        FinishReason::Error(Some(error)) if error.retryable => {
            return Err(Status::unavailable(error.message.clone()));
        }
        FinishReason::Error(_) => return Err(Status::internal("engine failed during generation")),
        FinishReason::Abort | FinishReason::Repetition(_) => (PbFinishReason::Aborted as i32, None),
    };

    Ok(pb::FinishInfo {
        num_output_tokens: finished.usage.output_token_count as u32,
        finish_reason,
        stop_reason,
        kv_transfer_params: finished.kv_transfer_params.as_deref().and_then(json_to_proto_struct),
        ec_transfer_params: finished.ec_transfer_params.as_deref().and_then(json_to_proto_struct),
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
// KV transfer params conversion (serde_json::Value ↔ prost_types::Struct)
// ========================================================================================

/// Largest integer exactly representable as `f64` (2^53 - 1). Integral
/// numbers within this bound are emitted as JSON integers so consumers
/// expecting ints (e.g. `image_grid_thw`) don't see `16.0`.
const MAX_SAFE_INTEGER_F64: f64 = ((1u64 << 53) - 1) as f64;

pub(super) fn proto_struct_to_json(s: &prost_types::Struct) -> serde_json::Value {
    serde_json::Value::Object(
        s.fields.iter().map(|(k, v)| (k.clone(), proto_value_to_json(v))).collect(),
    )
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
    use prost::Message as _;
    use vllm_engine_core_client::protocol::output::{RequestError, StopReason};
    use vllm_engine_core_client::protocol::sampling_mask::SamplingMask;
    use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputBackend;
    use vllm_text::{
        FinishReason, Finished, Prompt, SamplingHints, SamplingLimits, lower_sampling_params,
    };
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::pb::finish_info::{FinishReason as PbFinishReason, StopReason as PbStopReason};
    use super::{
        ResponseOpts, json_to_proto_struct, pb, to_finish_info, to_sequence_output, to_text_request,
    };
    use crate::model_names::ServedModelNames;

    /// The mapping does not rely on its caller having checked the settings
    /// first: a setting with no field is rejected, never dropped.
    #[test]
    fn generation_to_proto_rejects_a_setting_without_a_field() {
        let sampling_params = super::SamplingParams {
            routed_experts_prompt_start: Some(1),
            ..Default::default()
        };
        let status = super::generation_to_proto(
            sampling_params,
            super::TextDecodeOptions::default(),
            None,
            None,
            None,
        )
        .unwrap_err();

        assert_eq!(status.code(), tonic::Code::Unimplemented, "{status:?}");
    }

    fn served() -> ServedModelNames {
        ServedModelNames::new(vec!["test-model".to_string()])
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
    fn grpc_rejects_zero_stream_interval() {
        for stream in [false, true] {
            let request = pb::GenerateRequest {
                stream_interval: Some(0),
                ..base_request()
            };
            let status = to_text_request(request, stream, &served()).unwrap_err();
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
            let text = to_text_request(decoded, stream, &served()).unwrap();
            let engine = vllm_text::lower_text_request(
                text,
                vec![1],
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
            let text = to_text_request(request, false, &served()).unwrap();
            let prepared = vllm_text::lower_text_request(
                text,
                vec![1],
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
            to_text_request(decoded, false, &served())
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
        let chat_template_kwargs =
            serde_json::json!({"enable_thinking": false, "reasoning_effort": "high"});
        for (gate, budget) in [
            (None, None),
            (
                Some(pb::EngineReasoningGate {
                    reasoning_ended: Some(false),
                    chat_template_kwargs: json_to_proto_struct(&chat_template_kwargs),
                }),
                Some(0),
            ),
            (
                Some(pb::EngineReasoningGate {
                    reasoning_ended: Some(true),
                    chat_template_kwargs: None,
                }),
                Some(128),
            ),
            (Some(pb::EngineReasoningGate::default()), Some(-1)),
        ] {
            let expected = (
                serde_json::json!({
                    "chat_template_kwargs": gate
                        .as_ref()
                        .and_then(|gate| gate.chat_template_kwargs.as_ref())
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
                let text = to_text_request(request, stream, &served())
                    .expect("reasoning controls accepted");
                let engine = vllm_text::lower_text_request(
                    text,
                    vec![1],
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
                let text = to_text_request(decoded, stream, &served()).expect("convert request");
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
        let text = to_text_request(req, false, &served()).expect("convert ok");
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
                    payload: json_to_proto_struct(&serde_json::json!({"source": "g2"})),
                }],
            }),
            ..base_request()
        };

        let text = to_text_request(req, false, &served()).expect("convert ok");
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

    #[test]
    fn absent_seed_is_none() {
        let req = pb::GenerateRequest {
            sampling: Some(pb::RandomSampling {
                seed: None,
                ..Default::default()
            }),
            ..base_request()
        };
        let text = to_text_request(req, false, &served()).expect("convert ok");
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
        let text = to_text_request(req, false, &served()).expect("convert ok");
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
            let text = to_text_request(req, false, &served()).expect("convert ok");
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
                let text = to_text_request(decoded, stream, &served()).unwrap();
                let engine = vllm_text::lower_text_request(
                    text,
                    vec![1],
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
        let text = to_text_request(req, false, &served()).expect("convert ok");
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
        let text = to_text_request(req, false, &served()).expect("convert ok");
        assert_eq!(text.sampling_params.skip_reading_prefix_cache, None);
        // Prompt conversion still succeeds and reaches the expected variant.
        assert!(matches!(text.prompt, Prompt::Text(s) if s == "hi"));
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
}
