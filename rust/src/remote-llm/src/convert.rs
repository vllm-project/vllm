// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Conversion from internal token requests to gRPC protobuf types.

use std::num::NonZeroU32;

use serde_json::Value;
use uuid::Uuid;
use vllm_engine_core_client::protocol::dtype::TensorDtype;
use vllm_engine_core_client::protocol::multimodal::MmModality;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputConstraint;
use vllm_engine_core_client::protocol::tensor::WireArrayData;
use vllm_llm::{
    Error as LlmError, GenerateRequest, Logprobs, PositionLogprobs, PreExpandedMediaItem,
    TokenLogprob,
};
use vllm_proto as pb;
use vllm_proto::kv_cache_parameters::EcTransferParamsEncoding::EcTransferParamsJson;
use vllm_proto::kv_cache_parameters::KvTransferParamsEncoding::KvTransferParamsJson;

/// Encode an already lowered token request for a remote generation RPC.
pub(crate) fn to_grpc_request(
    rpc_request_id: Uuid,
    request: GenerateRequest,
) -> Result<pb::GenerateRequest, LlmError> {
    let sampling_params = request.sampling_params;
    let (stop_strings, skip_special_tokens) = request
        .stop_strings
        .map(|stop| (stop.strings, stop.skip_special_tokens))
        .unwrap_or_default();
    // The worker decodes only when asked for text, and matching stop strings
    // needs decoding, so ask for the text then, although it goes unused.
    let output_text = !stop_strings.is_empty();
    let kwargs = request
        .reasoning_parser_kwargs
        .filter(|k| !k.chat_template_kwargs.is_empty())
        .map(|kwargs| {
            pb::engine_reasoning_gate::ChatTemplateKwargsEncoding::ChatTemplateKwargsJson(
                Value::Object(kwargs.chat_template_kwargs.into_iter().collect()).to_string(),
            )
        });
    let logprob_token_ids = sampling_params.logprob_token_ids.filter(|ids| !ids.is_empty());
    let media = request
        .mm_raw
        .unwrap_or_default()
        .into_iter()
        .map(pre_expanded_media_to_proto)
        .collect::<Result<Vec<_>, _>>()?;
    let mut extra_args = sampling_params.extra_args.unwrap_or_default();
    let kv = pb::KvCacheParameters {
        cache_salt: request.cache_salt.unwrap_or_default(),
        bypass_prefix_cache: sampling_params.skip_reading_prefix_cache.unwrap_or(false),
        kv_transfer_params_encoding: extra_args
            .remove("kv_transfer_params")
            .map(|params| KvTransferParamsJson(params.to_string())),
        ec_transfer_params_encoding: extra_args
            .remove("ec_transfer_params")
            .map(|params| EcTransferParamsJson(params.to_string())),
    };
    Ok(pb::GenerateRequest {
        request_id: rpc_request_id.to_string(),
        prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
            ids: request.prompt_token_ids,
        })),
        media,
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
            repetition_penalty: Some(sampling_params.repetition_penalty),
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
            // The worker compiles the constraint with its own configured backend.
            structured_output: sampling_params
                .structured_outputs
                .map(|outputs| structured_output_to_proto(outputs.params.constraint)),
            ..Default::default()
        }),
        stopping: Some(pb::StoppingCriteria {
            max_new_tokens: sampling_params.max_tokens,
            min_new_tokens: sampling_params.min_tokens,
            stop_token_ids: sampling_params.stop_token_ids,
            // The worker matches them on the same token as the text layer above
            // and ends the request itself, so that the request finishes
            // normally instead of being cancelled when that layer stops reading.
            stop_strings,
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
            output_text: Some(output_text),
            skip_special_tokens,
            output_token_ids: true,
            prompt_token_ids: true,
            output_logprobs: sampling_params.logprobs.is_some() || logprob_token_ids.is_some(),
            output_candidates: candidates_to_proto(sampling_params.logprobs, logprob_token_ids),
            prompt_logprobs: sampling_params.prompt_logprobs.is_some(),
            prompt_candidates: candidates_to_proto(sampling_params.prompt_logprobs, None),
            prompt_media: false,
        }),
        extra_args_json: (!extra_args.is_empty())
            .then(|| Value::Object(extra_args.into_iter().collect()).to_string()),
        priority: request.priority,
        session_id: request.session_id,
        stream_interval: sampling_params.stream_interval.map(NonZeroU32::get),
        watermarking: Some(sampling_params.watermarking),
        kv: Some(kv),
        engine_reasoning_gate: (request.reasoning_ended.is_some() || kwargs.is_some()).then_some(
            pb::EngineReasoningGate {
                reasoning_ended: request.reasoning_ended,
                chat_template_kwargs_encoding: kwargs,
            },
        ),
        ..Default::default()
    })
}

/// Select the candidates to return besides the sampled or prompt token. Token
/// IDs take precedence, as the worker derives their count.
fn candidates_to_proto(
    count: Option<i32>,
    token_ids: Option<Vec<u32>>,
) -> Option<pb::CandidateTokens> {
    use pb::candidate_tokens::Select;

    let select = match (token_ids, count) {
        (Some(ids), _) => Select::TokenIds(pb::TokenIds { ids }),
        (None, None | Some(0)) => return None,
        (None, Some(-1)) => Select::All(true),
        (None, Some(count)) => Select::TopN(count as u32),
    };
    Some(pb::CandidateTokens {
        select: Some(select),
    })
}

/// Rebuild logprobs from the parallel per-token arrays of a `PromptInfo` or
/// `SequenceOutput`. `None` when the message carries no logprobs.
pub(crate) fn logprobs_from_proto(
    token_ids: &[u32],
    logprobs: &[f32],
    ranks: &[u32],
    candidates: &[pb::CandidateTokenInfo],
) -> Result<Option<Logprobs>, LlmError> {
    if logprobs.is_empty() && ranks.is_empty() && candidates.is_empty() {
        return Ok(None);
    }
    let len = token_ids.len();
    if logprobs.len() != len
        || ranks.len() != len
        || !(candidates.is_empty() || candidates.len() == len)
    {
        return Err(LlmError::Remote {
            message: "logprobs, ranks and candidate_tokens must align with token_ids".to_owned(),
        });
    }
    let positions = (0..len)
        .map(|index| {
            let token = TokenLogprob {
                token_id: token_ids[index],
                logprob: logprobs[index],
                rank: ranks[index],
            };
            let candidates = candidates.get(index).into_iter().flat_map(|info| &info.tokens);
            PositionLogprobs {
                entries: std::iter::once(token)
                    .chain(candidates.map(|candidate| TokenLogprob {
                        token_id: candidate.id,
                        logprob: candidate.logprob,
                        rank: candidate.rank,
                    }))
                    .collect(),
            }
        })
        .collect();
    Ok(Some(Logprobs { positions }))
}

fn pre_expanded_media_to_proto(item: PreExpandedMediaItem) -> Result<pb::MediaItem, LlmError> {
    let modality = match item.modality {
        MmModality::Image => pb::Modality::Image,
        MmModality::Video => pb::Modality::Video,
        MmModality::Audio => pb::Modality::Audio,
    } as i32;
    let is_embed = match &item.placeholder.is_embed {
        None => Vec::new(),
        Some(mask) => {
            if mask.dtype != TensorDtype::Bool || mask.shape != [item.placeholder.length] {
                return Err(LlmError::InvalidMultimodalInput {
                    message: "placeholder is_embed must be a boolean tensor of shape [length]"
                        .to_owned(),
                });
            }
            let WireArrayData::RawView(bytes) = &mask.data else {
                return Err(LlmError::InvalidMultimodalInput {
                    message: "placeholder is_embed must be stored inline".to_owned(),
                });
            };
            // Empty `is_embed` on the wire means every token receives an embedding.
            if bytes.iter().all(|&byte| byte != 0) {
                Vec::new()
            } else {
                bytes.iter().map(|&byte| byte != 0).collect()
            }
        }
    };
    Ok(pb::MediaItem {
        modality,
        source: Some(pb::media_item::Source::Expanded(pb::ExpandedMedia {
            source: Some(pb::expanded_media::Source::RawBytes(item.bytes.to_vec())),
            offset: item.placeholder.offset as u64,
            length: item.placeholder.length as u64,
            is_embed,
            // A uuid keys the item instead of its bytes, and the worker rejects
            // an item that carries both keys.
            mm_hash: item.uuid.is_none().then_some(item.mm_hash),
        })),
        mime_type: item.mime_type.unwrap_or_default(),
        uuid: item.uuid.unwrap_or_default(),
    })
}

/// Convert a structured-output constraint to its proto form. Constraint options
/// are not carried: the engine reads them from its own config.
fn structured_output_to_proto(constraint: StructuredOutputConstraint) -> pb::StructuredOutput {
    use pb::structured_output::{Kind, StringChoices};

    let kind = match constraint {
        StructuredOutputConstraint::Json(Value::String(schema)) => Kind::Json(schema),
        StructuredOutputConstraint::Json(schema) => Kind::Json(schema.to_string()),
        StructuredOutputConstraint::Regex(regex) => Kind::Regex(regex),
        StructuredOutputConstraint::Choice(choices) => Kind::Choice(StringChoices { choices }),
        StructuredOutputConstraint::Grammar(grammar) => Kind::Grammar(grammar),
        StructuredOutputConstraint::JsonObject => Kind::JsonObject(true),
        StructuredOutputConstraint::StructuralTag(tag) => Kind::StructuralTag(tag),
    };
    pb::StructuredOutput { kind: Some(kind) }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;
    use uuid::Uuid;
    use vllm_engine_core_client::protocol::request::ReasoningParserKwargs;
    use vllm_llm::StopStrings;
    use vllm_proto::candidate_tokens::Select;

    use super::*;

    /// A one-token request with no options set, for tests to fill in.
    fn base_request() -> GenerateRequest {
        GenerateRequest {
            request_id: String::new(),
            prompt_token_ids: vec![1],
            sampling_params: Default::default(),
            mm_features: None,
            mm_raw: None,
            arrival_time: None,
            cache_salt: None,
            trace_headers: None,
            priority: 0,
            data_parallel_rank: None,
            session_id: None,
            kv_hints: None,
            reasoning_parser_kwargs: None,
            reasoning_ended: None,
            lora_request: None,
            stop_strings: None,
        }
    }

    #[test]
    fn logprob_counts_and_token_ids_select_candidates() {
        for (count, token_ids, expected) in [
            (None, None, None),
            (Some(0), None, None),
            (Some(5), None, Some(Select::TopN(5))),
            (Some(-1), None, Some(Select::All(true))),
            (
                Some(2),
                Some(vec![7, 9]),
                Some(Select::TokenIds(pb::TokenIds { ids: vec![7, 9] })),
            ),
        ] {
            let candidates = candidates_to_proto(count, token_ids);
            assert_eq!(candidates.and_then(|c| c.select), expected);
        }
    }

    #[test]
    fn logprobs_must_align_with_token_ids() {
        let candidates = [pb::CandidateTokenInfo::default()];
        assert!(logprobs_from_proto(&[1], &[], &[], &[]).unwrap().is_none());
        assert!(logprobs_from_proto(&[1], &[-0.5], &[1], &[]).unwrap().is_some());
        for (logprobs, ranks, candidates) in [
            (&[-0.5][..], &[1][..], &candidates[..]),
            (&[-0.5, -0.5], &[1], &[]),
            (&[-0.5, -0.5], &[1, 1], &candidates),
            (&[], &[], &candidates),
        ] {
            assert!(logprobs_from_proto(&[1, 2], logprobs, ranks, candidates).is_err());
        }
    }

    /// Stop strings reach the worker with the decode option their matching
    /// depends on, and with text output on, without which the worker does not
    /// decode. Without stop strings, the worker skips decoding.
    #[test]
    fn stop_strings_reach_the_worker_with_text_output() {
        let encode = |stop_strings| {
            let request = GenerateRequest {
                stop_strings,
                ..base_request()
            };
            let request = to_grpc_request(Uuid::nil(), request).expect("encode request");
            let (stopping, response) = (request.stopping.unwrap(), request.response.unwrap());
            (
                stopping.stop_strings,
                response.output_text,
                response.skip_special_tokens,
            )
        };

        assert_eq!(encode(None), (vec![], Some(false), None));
        let stop_strings = StopStrings {
            strings: vec!["ll".to_string()],
            skip_special_tokens: Some(false),
        };
        assert_eq!(
            encode(Some(stop_strings)),
            (vec!["ll".to_string()], Some(true), Some(false))
        );
    }

    #[test]
    fn transfer_params_use_dedicated_grpc_fields() {
        let kv = json!({"remote_block_ids": [u64::MAX]});
        let ec = json!({"remote_mm_hashes": ["image-1"]});
        for custom in [None, Some(json!({"scale": 1.0}))] {
            let mut args = HashMap::from([
                ("kv_transfer_params".to_owned(), kv.clone()),
                ("ec_transfer_params".to_owned(), ec.clone()),
            ]);
            if let Some(value) = &custom {
                args.insert("custom".to_owned(), value.clone());
            }
            let mut request = base_request();
            request.sampling_params.extra_args = Some(args);

            let grpc = to_grpc_request(Uuid::nil(), request).unwrap();
            let cache = grpc.kv.unwrap();
            assert_eq!(
                cache.kv_transfer_params_encoding,
                Some(KvTransferParamsJson(kv.to_string()))
            );
            assert_eq!(
                cache.ec_transfer_params_encoding,
                Some(EcTransferParamsJson(ec.to_string()))
            );
            assert_eq!(
                grpc.extra_args_json,
                custom.map(|value| json!({"custom": value}).to_string())
            );
        }
    }

    #[test]
    fn ec_transfer_params_do_not_require_kv_transfer_params() {
        let ec = json!({"do_remote_encode": true});
        let mut request = base_request();
        request.sampling_params.extra_args = Some(HashMap::from([(
            "ec_transfer_params".to_owned(),
            ec.clone(),
        )]));

        let grpc = to_grpc_request(Uuid::nil(), request).unwrap();
        assert_eq!(
            grpc.kv.unwrap().ec_transfer_params_encoding,
            Some(EcTransferParamsJson(ec.to_string()))
        );
    }

    #[test]
    fn template_kwargs_keep_exact_numbers() {
        let kwargs = json!({"nested": [u64::MAX, -9_007_199_254_740_993i64, 1.0]});
        let request = GenerateRequest {
            reasoning_parser_kwargs: Some(ReasoningParserKwargs {
                chat_template_kwargs: HashMap::from([("kwargs".to_string(), kwargs.clone())]),
            }),
            ..base_request()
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

    #[test]
    fn pre_expanded_media_encodes_raw_bytes_placeholder_and_content_hash() {
        use vllm_engine_core_client::protocol::multimodal::PlaceholderRange;
        use vllm_engine_core_client::protocol::tensor::WireTensor;

        let request = GenerateRequest {
            mm_raw: Some(vec![
                PreExpandedMediaItem {
                    modality: MmModality::Image,
                    bytes: vec![0x89, 0x50, 0x4e, 0x47].into(),
                    mime_type: Some("image/png".to_owned()),
                    uuid: None,
                    mm_hash: "content:abc123".to_owned(),
                    placeholder: PlaceholderRange {
                        offset: 2,
                        length: 4,
                        is_embed: Some(WireTensor::from_bool(vec![4], vec![true; 4]).unwrap()),
                    },
                },
                PreExpandedMediaItem {
                    modality: MmModality::Image,
                    bytes: vec![0xff, 0xd8].into(),
                    mime_type: None,
                    uuid: Some("caller-id".to_owned()),
                    mm_hash: "content:def456".to_owned(),
                    placeholder: PlaceholderRange {
                        offset: 8,
                        length: 3,
                        is_embed: Some(
                            WireTensor::from_bool(vec![3], vec![false, true, false]).unwrap(),
                        ),
                    },
                },
            ]),
            ..base_request()
        };

        let grpc = to_grpc_request(Uuid::nil(), request).expect("encode request");
        assert_eq!(grpc.media.len(), 2);

        let first = &grpc.media[0];
        assert_eq!(first.modality(), pb::Modality::Image);
        assert_eq!(first.mime_type, "image/png");
        // Content hash must never be placed in `uuid`.
        assert!(first.uuid.is_empty());
        assert_eq!(
            first.source,
            Some(pb::media_item::Source::Expanded(pb::ExpandedMedia {
                source: Some(pb::expanded_media::Source::RawBytes(vec![
                    0x89, 0x50, 0x4e, 0x47
                ])),
                offset: 2,
                length: 4,
                // All-true masks are omitted on the wire.
                is_embed: Vec::new(),
                mm_hash: Some("content:abc123".to_owned()),
            }))
        );

        let second = &grpc.media[1];
        assert_eq!(second.uuid, "caller-id");
        assert_eq!(
            second.source,
            Some(pb::media_item::Source::Expanded(pb::ExpandedMedia {
                source: Some(pb::expanded_media::Source::RawBytes(vec![0xff, 0xd8])),
                offset: 8,
                length: 3,
                is_embed: vec![false, true, false],
                // The uuid keys the item, and the worker takes only one key.
                mm_hash: None,
            }))
        );
    }
}
