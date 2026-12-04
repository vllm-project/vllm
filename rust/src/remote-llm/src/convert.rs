// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Conversion from internal token requests to gRPC protobuf types.

use serde_json::Value;
use uuid::Uuid;
use vllm_llm::{Error as LlmError, GenerateRequest};
use vllm_proto as pb;

/// Encode an already lowered token request for a remote generation RPC.
pub(crate) fn to_grpc_request(
    rpc_request_id: Uuid,
    request: GenerateRequest,
) -> Result<pb::GenerateRequest, LlmError> {
    let sampling_params = request.sampling_params;
    let kwargs = request
        .reasoning_parser_kwargs
        .filter(|k| !k.chat_template_kwargs.is_empty())
        .map(|kwargs| {
            pb::engine_reasoning_gate::ChatTemplateKwargsEncoding::ChatTemplateKwargsJson(
                Value::Object(kwargs.chat_template_kwargs.into_iter().collect()).to_string(),
            )
        });
    Ok(pb::GenerateRequest {
        request_id: rpc_request_id.to_string(),
        prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
            ids: request.prompt_token_ids,
        })),
        temperature: Some(sampling_params.temperature),
        sampling: Some(pb::RandomSampling {
            num_sequences: 1,
            top_p: Some(sampling_params.top_p),
            top_k: Some(sampling_params.top_k),
            min_p: Some(sampling_params.min_p),
            seed: sampling_params.seed,
        }),
        decoding: Some(pb::DecodingParameters {
            presence_penalty: Some(sampling_params.presence_penalty),
            frequency_penalty: Some(sampling_params.frequency_penalty),
            repetition_penalty: sampling_params.repetition_penalty,
            repetition_detection: sampling_params.repetition_detection.map(|r| {
                pb::RepetitionDetectionParams {
                    max_pattern_size: r.max_pattern_size,
                    min_pattern_size: r.min_pattern_size,
                    min_count: r.min_count,
                }
            }),
            allowed_token_ids: sampling_params.allowed_token_ids.unwrap_or_default(),
            logit_bias: sampling_params.logit_bias.unwrap_or_default(),
            bad_words_token_ids: sampling_params
                .bad_words_token_ids
                .unwrap_or_default()
                .into_iter()
                .map(|ids| pb::TokenIds { ids })
                .collect(),
            ..Default::default()
        }),
        stopping: Some(pb::StoppingCriteria {
            max_new_tokens: sampling_params.max_tokens,
            min_new_tokens: sampling_params.min_tokens,
            stop_token_ids: sampling_params.stop_token_ids,
            ignore_eos: sampling_params.eos_token_id.is_none(),
            thinking_token_budget: sampling_params
                .thinking_token_budget
                .map(i64::try_from)
                .transpose()
                .map_err(|_| LlmError::Unsupported {
                    field: "thinking_token_budget above i64::MAX",
                })?,
            ..Default::default()
        }),
        response: Some(pb::ResponseOptions {
            output_text: Some(false),
            output_token_ids: true,
            prompt_token_ids: true,
            ..Default::default()
        }),
        priority: request.priority,
        session_id: request.session_id,
        watermarking: Some(sampling_params.watermarking),
        kv: Some(pb::KvCacheParameters {
            cache_salt: request.cache_salt.unwrap_or_default(),
            bypass_prefix_cache: sampling_params.skip_reading_prefix_cache.unwrap_or(false),
            ..Default::default()
        }),
        engine_reasoning_gate: (request.reasoning_ended.is_some() || kwargs.is_some()).then_some(
            pb::EngineReasoningGate {
                reasoning_ended: request.reasoning_ended,
                chat_template_kwargs_encoding: kwargs,
            },
        ),
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;
    use uuid::Uuid;
    use vllm_engine_core_client::protocol::request::ReasoningParserKwargs;
    use vllm_llm::GenerateRequest;

    use super::{pb, to_grpc_request};

    #[test]
    fn template_kwargs_keep_exact_numbers() {
        let kwargs = json!({"nested": [u64::MAX, -9_007_199_254_740_993i64, 1.0]});
        let request = GenerateRequest {
            request_id: String::new(),
            prompt_token_ids: vec![1],
            sampling_params: Default::default(),
            mm_features: None,
            arrival_time: None,
            cache_salt: None,
            trace_headers: None,
            priority: 0,
            data_parallel_rank: None,
            session_id: None,
            kv_hints: None,
            reasoning_parser_kwargs: Some(ReasoningParserKwargs {
                chat_template_kwargs: HashMap::from([("kwargs".to_string(), kwargs.clone())]),
            }),
            reasoning_ended: None,
            lora_request: None,
        };

        let grpc = to_grpc_request(Uuid::nil(), request).unwrap();
        let Some(pb::engine_reasoning_gate::ChatTemplateKwargsEncoding::ChatTemplateKwargsJson(
            json,
        )) = grpc.engine_reasoning_gate.unwrap().chat_template_kwargs_encoding
        else {
            panic!("expected chat_template_kwargs_json");
        };
        assert_eq!(json, json!({"kwargs": kwargs}).to_string());
    }
}
