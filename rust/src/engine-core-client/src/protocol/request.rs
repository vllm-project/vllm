// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeMap, HashMap};

use bytes::Bytes;
use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use serde_default::DefaultFromSerde;
use serde_tuple::{Deserialize_tuple, Serialize_tuple};
use serde_with::serde_as;
use uuid::Uuid;

use crate::prompt_block_hasher::{HashRequest, LoraKey};
use crate::protocol::dtype::{ModelDtype, TensorDtype};
use crate::protocol::handshake::EngineCoreReadyResponse;
use crate::protocol::kv_hints::KvHintsEnvelope;
use crate::protocol::multimodal::MmFeatures;
use crate::protocol::pooling::EngineCorePoolingParams;
use crate::protocol::sampling::EngineCoreSamplingParams;
use crate::protocol::tensor::{WireNdArray, WireTensor};
use crate::protocol::{decode_msgpack, lora};
use crate::{Error, Result};

/// Request types are encoded as single-byte protocol constants so they can be
/// sent over the ZMQ socket without an extra encoding step.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/v1/engine/__init__.py#L217-L228>
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EngineCoreRequestType {
    Add = 0,
    Abort = 1,
    StartDpWave = 2,
    Utility = 3,
}

impl EngineCoreRequestType {
    /// Decode the single-byte request type frame used on the engine input
    /// socket. Returns `None` for unrecognized values.
    pub fn from_frame(frame: &[u8]) -> Option<Self> {
        let [value] = frame else {
            return None;
        };

        match value {
            0 => Some(Self::Add),
            1 => Some(Self::Abort),
            2 => Some(Self::StartDpWave),
            3 => Some(Self::Utility),
            _ => None,
        }
    }

    /// Encode the request type as the single-byte frame used on the engine
    /// input socket.
    pub fn to_frame(self) -> Bytes {
        Bytes::from_static(match self {
            Self::Add => b"\x00",
            Self::Abort => b"\x01",
            Self::StartDpWave => b"\x02",
            Self::Utility => b"\x03",
        })
    }
}

/// Extra kwargs consumed by engine-side reasoning parsers.
///
/// Original Python construction point:
/// <https://github.com/vllm-project/vllm/blob/cec2ec11760f9f3beabd4c90451936078bf91533/vllm/entrypoints/openai/chat_completion/serving.py#L367-L369>
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReasoningParserKwargs {
    /// Effective kwargs visible to the chat template for this request.
    #[serde(default)]
    pub chat_template_kwargs: HashMap<String, serde_json::Value>,
}

/// Engine-core add-request payload sent from frontend to engine.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/3f5bd482f5c1a5dbdffbbf68d624e20bb7032013/vllm/v1/engine/__init__.py#L80-L129>
#[derive(Debug, Clone, PartialEq, Serialize_tuple, Deserialize_tuple, DefaultFromSerde)]
pub struct EngineCoreRequest {
    pub request_id: String,
    /// A rank-1 uint32 array, so that a long prompt goes in its own auxiliary
    /// frame and the engine copies it into a buffer, not one int per token.
    pub prompt_token_ids: Option<WireNdArray>,
    /// Multimodal features attached to the request.
    pub mm_features: Option<MmFeatures>,
    pub sampling_params: Option<EngineCoreSamplingParams>,
    pub pooling_params: Option<EngineCorePoolingParams>,
    pub arrival_time: f64,
    #[serde(default)]
    pub lora_request: Option<lora::LoraRequest>,
    #[serde(default)]
    pub cache_salt: Option<String>,
    #[serde(default)]
    pub data_parallel_rank: Option<u32>,
    /// Row-major `[num_tokens, hidden_size]` prompt embeddings, converted to
    /// the model dtype before submission (possibly in an auxiliary frame).
    #[serde(default)]
    pub prompt_embeds: Option<WireTensor>,
    /// Per-position mask for mixed-mode inputs (e.g. chat completion with
    /// `prompt_embeds` content parts). `Some(true)` means real token id;
    /// `Some(false)` means the position uses a pre-computed entry from
    /// `prompt_embeds`. `None` for pure-tokens and pure-embeds requests.
    #[serde(default)]
    pub prompt_is_token_ids: Option<Vec<bool>>,
    /// Index of the client, used to ensure outputs are sent back to the same
    /// client when scaling out the frontend.
    #[serde(default)]
    pub client_index: u32,
    /// In DP mode, indicates which wave this request is expected to belong to.
    #[serde(default)]
    pub current_wave: u32,
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub trace_headers: Option<BTreeMap<String, String>>,
    #[serde(default)]
    pub resumable: bool,
    /// Original user-provided request ID, used for output reporting and aborts.
    #[serde(default)]
    pub external_req_id: Option<String>,
    #[serde(default)]
    pub reasoning_ended: Option<bool>,
    /// Reasoning-parser kwargs forwarded from the frontend to the
    /// structured-output backend.
    #[serde(default)]
    pub reasoning_parser_kwargs: Option<ReasoningParserKwargs>,
    /// If `true`, the request should be added to the scheduler's waiting queue
    /// and immediately aborted, so connector-side cleanup runs via the
    /// standard `request_finished` hook.
    #[serde(default)]
    pub abort_immediately: bool,
    /// Stable session identity shared by related requests.
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub kv_hints: Option<KvHintsEnvelope>,
    /// Hashes of the prompt's full blocks, computed with the engine's
    /// [`PrefixHashConfig`](crate::protocol::handshake::PrefixHashConfig) so
    /// the engine doesn't hash the prompt itself. They must include any extra
    /// keys the engine would add (LoRA, multimodal, cache salt).
    #[serde(default)]
    pub block_hashes: Option<Vec<BlockHash>>,
}

/// A prefix-cache block hash, carried as msgpack bin like Python `bytes`.
#[serde_as]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BlockHash(#[serde_as(as = "serde_with::Bytes")] pub Vec<u8>);

impl<'a> From<&'a lora::LoraRequest> for LoraKey<'a> {
    fn from(lora: &'a lora::LoraRequest) -> Self {
        Self {
            name: &lora.lora_name,
            path: &lora.lora_path,
            version: lora.lora_version.as_deref(),
        }
    }
}

impl EngineCoreRequest {
    pub(crate) fn to_hash_request(&self) -> Option<HashRequest<'_>> {
        Some(HashRequest {
            token_ids: self.prompt_token_ids.as_ref()?.to_u32_vec()?.into(),
            cache_salt: self.cache_salt.as_deref(),
            lora: self.lora_request.as_ref().map(Into::into),
            has_mm_features: self.mm_features.as_ref().is_some_and(|features| !features.is_empty()),
            has_prompt_embeds: self.prompt_embeds.is_some(),
            is_mixed_prompt: self.prompt_is_token_ids.is_some(),
        })
    }

    /// Check that prompt embeddings agree with the token IDs and mask sent with
    /// them: `prompt_is_token_ids` and `prompt_token_ids` are both absent for
    /// pure embeddings, and both have `num_tokens` entries for mixed prompts.
    pub fn validate(&self) -> Result<()> {
        let Some(embeds) = &self.prompt_embeds else {
            return Ok(());
        };
        let invalid = |message: String| Error::InvalidPromptEmbeds { message };
        let [rows, width] = embeds.shape[..] else {
            return Err(invalid(format!(
                "expected a rank-2 tensor, got shape {:?}",
                embeds.shape
            )));
        };
        if rows == 0 || width == 0 {
            return Err(invalid(format!("shape {rows}x{width} is empty")));
        }
        if !matches!(
            embeds.dtype,
            TensorDtype::Bf16 | TensorDtype::F16 | TensorDtype::F32
        ) {
            return Err(invalid(
                "embeddings must be bfloat16, float16 or float32".to_string(),
            ));
        }
        embeds.validate_inline().map_err(invalid)?;
        match (&self.prompt_is_token_ids, &self.prompt_token_ids) {
            (None, None) => {}
            (Some(mask), Some(ids))
                if mask.len() == rows
                    && ids.shape == [rows]
                    && ids.dtype.scalar == TensorDtype::U32
                    && ids
                        .data
                        .as_raw_view()
                        .is_some_and(|bytes| rows.checked_mul(4) == Some(bytes.len())) => {}
            _ => {
                return Err(invalid(format!(
                    "token IDs and mask must both have {rows} entries for mixed prompts, \
                     or both be absent for pure embeddings"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn prepare_for_submit<'a>(
        &mut self,
        engines: impl Iterator<Item = &'a EngineCoreReadyResponse>,
    ) -> Result<()> {
        self.validate()?;
        let Some(embeds) = &mut self.prompt_embeds else {
            return Ok(());
        };
        let invalid = |message: String| Error::InvalidPromptEmbeds { message };
        let mut target = None;
        for engine in engines {
            engine
                .validate_prompt_embeds(embeds.shape[0], embeds.shape[1])
                .map_err(invalid)?;
            if target.replace(engine.dtype).is_some_and(|dtype| dtype != engine.dtype) {
                return Err(invalid("engines disagree on model dtype".to_string()));
            }
        }
        let dtype = target.ok_or_else(|| invalid("no engine is ready".to_string()))?;
        // EngineCore hashes raw embedding bytes without their dtype. Normalize before hashing.
        if !matches!(
            (embeds.dtype, dtype),
            (TensorDtype::F32, ModelDtype::Float32)
                | (TensorDtype::F16, ModelDtype::Float16)
                | (TensorDtype::Bf16, ModelDtype::BFloat16)
        ) {
            let values = embeds.to_f32_vec().map_err(invalid)?;
            let shape = embeds.shape.clone();
            *embeds = match dtype {
                ModelDtype::Float32 => WireTensor::from_f32(shape, values),
                ModelDtype::Float16 => {
                    WireTensor::from_f16(shape, values.into_iter().map(f16::from_f32).collect())
                }
                ModelDtype::BFloat16 => {
                    WireTensor::from_bf16(shape, values.into_iter().map(bf16::from_f32).collect())
                }
            }
            .map_err(invalid)?;
            self.block_hashes = None;
        }
        // Python hashes embedding bytes but not the lookup mask. Isolate mixed
        // requests, including direct client calls, until the key includes it.
        if self.prompt_is_token_ids.is_some() {
            self.cache_salt = Some(Uuid::new_v4().to_string());
            self.block_hashes = None;
        }
        Ok(())
    }

    /// Extract large request tensors into ordered auxiliary frames.
    pub(crate) fn extract_aux_frames(&mut self, threshold: usize) -> Vec<Bytes> {
        let mut aux_frames = Vec::new();
        if let Some(ids) = &mut self.prompt_token_ids {
            ids.extract_aux_frame(&mut aux_frames, threshold);
        }
        if let Some(tensor) = &mut self.prompt_embeds {
            tensor.extract_aux_frame(&mut aux_frames, threshold);
        }
        if let Some(features) = &mut self.mm_features {
            for feature in features {
                feature.extract_aux_frames(&mut aux_frames, threshold);
            }
        }
        if let Some(params) = &mut self.sampling_params
            && let Some(ids) = &mut params.prompt_logprob_token_ids
        {
            ids.extract_aux_frame(&mut aux_frames, threshold);
        }
        aux_frames
    }

    /// Decode an add request from its payload frame and auxiliary frames
    /// (`[payload, aux...]`, without the request-type frame), resolving the
    /// arrays sent in auxiliary frames.
    pub fn from_frames(frames: &[Bytes]) -> Result<Self> {
        let payload = frames.first().ok_or_else(|| Error::ExtValueDecode {
            message: "missing add request payload frame".to_string(),
        })?;
        let mut request: Self = decode_msgpack(payload)?;
        request.resolve_aux_frames(frames)?;
        Ok(request)
    }

    /// Resolve the arrays sent in auxiliary frames, the inverse of
    /// [`Self::extract_aux_frames`].
    fn resolve_aux_frames(&mut self, frames: &[Bytes]) -> Result<()> {
        let resolve = |field: &str, result: std::result::Result<(), String>| {
            result.map_err(|message| Error::ExtValueDecode {
                message: format!("{field}: {message}"),
            })
        };
        if let Some(ids) = &mut self.prompt_token_ids {
            resolve("prompt_token_ids", ids.resolve_aux_frame(frames))?;
        }
        if let Some(tensor) = &mut self.prompt_embeds {
            resolve("prompt_embeds", tensor.resolve_aux_frame(frames))?;
        }
        if let Some(features) = &mut self.mm_features {
            for feature in features {
                resolve("mm_features", feature.resolve_aux_frames(frames))?;
            }
        }
        if let Some(params) = &mut self.sampling_params
            && let Some(ids) = &mut params.prompt_logprob_token_ids
        {
            resolve("prompt_logprob_token_ids", ids.resolve_aux_frame(frames))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rmpv::Value;

    use super::*;
    use crate::protocol::dtype::TensorDtype;
    use crate::protocol::kv_hints::{KvHintAction, KvHintsEnvelope};
    use crate::protocol::multimodal::{
        MmBatchedField, MmFeatureSpec, MmField, MmFieldElem, MmKwargValue, MmModality,
        PlaceholderRange,
    };
    use crate::protocol::sampling::EngineCoreSamplingParams;
    use crate::protocol::tensor::{WireArrayData, WireNdArray, WireTensor};
    use crate::protocol::{decode_value, encode_msgpack};
    use crate::test_utils::{decode_add_request, decode_prompt_token_ids};

    const AUX_FRAME_THRESHOLD: usize = 256;

    #[test]
    fn engine_core_request_serializes_as_full_array() {
        let request = EngineCoreRequest {
            request_id: "req-1".to_string(),
            prompt_token_ids: Some(vec![1, 2, 3].into()),
            sampling_params: Some(EngineCoreSamplingParams {
                max_tokens: 8,
                ..EngineCoreSamplingParams::for_test()
            }),
            arrival_time: 1234.5,
            client_index: 7,
            session_id: Some("session-1".to_string()),
            kv_hints: Some(KvHintsEnvelope {
                protocol_version: "0.1".to_string(),
                message_id: "msg-1".to_string(),
                actions: vec![KvHintAction {
                    action_id: "action-1".to_string(),
                    action_type: "example.action".to_string(),
                    action_version: "1.0".to_string(),
                    payload: BTreeMap::from([("key".to_string(), serde_json::json!("value"))]),
                }],
            }),
            ..EngineCoreRequest::default()
        };

        let encoded = encode_msgpack(&request).unwrap();
        let value = decode_value(&encoded).unwrap();
        let array = match value {
            Value::Array(array) => array,
            other => panic!("expected array, got {other:?}"),
        };

        assert_eq!(array.len(), 23);
        assert_eq!(array[0], Value::from("req-1"));
        assert_eq!(array[2], Value::Nil);
        assert_eq!(array[4], Value::Nil);
        assert_eq!(array[10], Value::Nil);
        assert_eq!(array[11], Value::from(7));
        assert_eq!(array[20], Value::from("session-1"));
        assert_matches!(&array[21], Value::Map(_));
        // `block_hashes`, filled in by the client.
        assert_eq!(array[22], Value::Nil);
    }

    #[test]
    fn engine_core_request_sends_prompt_token_ids_as_ndarray() {
        let ids = vec![1u32, 70_000, 129_279];
        let request = EngineCoreRequest {
            request_id: "req-1".to_string(),
            prompt_token_ids: Some(ids.clone().into()),
            ..EngineCoreRequest::default()
        };
        // A short prompt stays inline as a uint32 ndarray tuple.
        let mut short = request.clone();
        assert!(short.extract_aux_frames(AUX_FRAME_THRESHOLD).is_empty());
        let encoded = encode_msgpack(&short).unwrap();
        let Value::Array(array) = decode_value(&encoded).unwrap() else {
            panic!("expected array");
        };
        let Value::Array(wire) = &array[1] else {
            panic!("expected ndarray tuple");
        };
        assert_eq!(wire[0], Value::from("uint32"));
        assert_eq!(wire[1], Value::from(vec![Value::from(3)]));
        let decoded: EngineCoreRequest = rmp_serde::from_slice(&encoded).unwrap();
        assert_eq!(decoded, request);
        assert_eq!(decode_prompt_token_ids(&decoded), Some(ids));

        // A long prompt goes in its own auxiliary frame, without a copy.
        let long_ids: Vec<u32> = (0..AUX_FRAME_THRESHOLD as u32).collect();
        let mut long = EngineCoreRequest {
            prompt_token_ids: Some(long_ids.clone().into()),
            ..request
        };
        let aux_frames = long.extract_aux_frames(AUX_FRAME_THRESHOLD);
        assert_eq!(aux_frames.len(), 1);
        assert_eq!(
            aux_frames[0].as_ref(),
            bytemuck::cast_slice::<u32, u8>(&long_ids)
        );
        let encoded = encode_msgpack(&long).unwrap();
        let Value::Array(array) = decode_value(&encoded).unwrap() else {
            panic!("expected array");
        };
        let Value::Array(wire) = &array[1] else {
            panic!("expected ndarray tuple");
        };
        assert_eq!(wire[2], Value::from(1));
        let frames = [
            Bytes::from_static(b"\x00"),
            encoded.into(),
            aux_frames[0].clone(),
        ];
        assert_eq!(
            decode_prompt_token_ids(&decode_add_request(&frames)),
            Some(long_ids)
        );
    }

    #[test]
    fn engine_core_request_extracts_large_nested_tensors_in_wire_order() {
        let inline = vec![1_u8; AUX_FRAME_THRESHOLD - 1];
        let first_aux = vec![2_u8; AUX_FRAME_THRESHOLD];
        let second_aux = vec![3_u8; AUX_FRAME_THRESHOLD + 1];
        let first_aux_ptr = first_aux.as_ptr();
        let second_aux_ptr = second_aux.as_ptr();
        let mut request = EngineCoreRequest {
            mm_features: Some(vec![MmFeatureSpec {
                data: Some(BTreeMap::from([
                    (
                        "inline".to_string(),
                        MmFieldElem {
                            data: Some(MmKwargValue::Tensor(WireTensor::from_raw(
                                TensorDtype::U8,
                                vec![inline.len()],
                                inline,
                            ))),
                            field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
                        },
                    ),
                    (
                        "nested".to_string(),
                        MmFieldElem {
                            data: Some(MmKwargValue::List(vec![
                                MmKwargValue::Int(7),
                                MmKwargValue::Tensor(WireTensor::from_raw(
                                    TensorDtype::U8,
                                    vec![first_aux.len()],
                                    first_aux,
                                )),
                            ])),
                            field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
                        },
                    ),
                ])),
                modality: MmModality::Image,
                identifier: "id".to_string(),
                mm_position: PlaceholderRange {
                    offset: 0,
                    length: second_aux.len(),
                    is_embed: Some(WireTensor::from_raw(
                        TensorDtype::Bool,
                        vec![second_aux.len()],
                        second_aux,
                    )),
                },
                mm_hash: None,
                is_metadata_only: false,
            }]),
            ..EngineCoreRequest::default()
        };
        let original = request.clone();

        let aux_frames = request.extract_aux_frames(AUX_FRAME_THRESHOLD);

        assert_eq!(aux_frames.len(), 2);
        assert_eq!(aux_frames[0].as_ptr(), first_aux_ptr);
        assert_eq!(aux_frames[1].as_ptr(), second_aux_ptr);
        let feature = &request.mm_features.as_ref().unwrap()[0];
        let MmKwargValue::Tensor(inline) =
            feature.data.as_ref().unwrap()["inline"].data.as_ref().unwrap()
        else {
            panic!("expected inline tensor");
        };
        assert_matches!(inline.data, WireArrayData::RawView(_));
        let MmKwargValue::List(nested) =
            feature.data.as_ref().unwrap()["nested"].data.as_ref().unwrap()
        else {
            panic!("expected nested tensor list");
        };
        let MmKwargValue::Tensor(nested_tensor) = &nested[1] else {
            panic!("expected nested tensor");
        };
        assert_eq!(nested_tensor.data, WireArrayData::AuxIndex(1));
        assert_eq!(
            feature.mm_position.is_embed.as_ref().unwrap().data,
            WireArrayData::AuxIndex(2)
        );
        assert!(request.extract_aux_frames(AUX_FRAME_THRESHOLD).is_empty());

        // The engine side resolves them back into the original request.
        let frames = [Bytes::from(encode_msgpack(&request).unwrap())]
            .into_iter()
            .chain(aux_frames)
            .collect::<Vec<_>>();
        assert_eq!(EngineCoreRequest::from_frames(&frames).unwrap(), original);
    }

    #[test]
    fn engine_core_request_extracts_large_prompt_logprob_token_ids() {
        let ids = WireNdArray::from_i32(vec![AUX_FRAME_THRESHOLD, 1], vec![5; AUX_FRAME_THRESHOLD])
            .unwrap();
        let mut request = EngineCoreRequest {
            sampling_params: Some(EngineCoreSamplingParams {
                prompt_logprob_token_ids: Some(ids),
                ..EngineCoreSamplingParams::for_test()
            }),
            ..EngineCoreRequest::default()
        };
        let original = request.clone();

        let aux_frames = request.extract_aux_frames(AUX_FRAME_THRESHOLD);

        assert_eq!(aux_frames.len(), 1);
        assert_eq!(aux_frames[0].len(), AUX_FRAME_THRESHOLD * 4);
        let params = request.sampling_params.as_ref().unwrap();
        assert_eq!(
            params.prompt_logprob_token_ids.as_ref().unwrap().data,
            WireArrayData::AuxIndex(1)
        );

        let frames = [Bytes::from(encode_msgpack(&request).unwrap())]
            .into_iter()
            .chain(aux_frames)
            .collect::<Vec<_>>();
        assert_eq!(EngineCoreRequest::from_frames(&frames).unwrap(), original);
    }

    fn prompt_embeds_request(
        rows: usize,
        hidden: usize,
        mask: Option<Vec<bool>>,
    ) -> EngineCoreRequest {
        EngineCoreRequest {
            prompt_token_ids: mask
                .as_ref()
                .map(|_| WireNdArray::from_u32(vec![rows], vec![7; rows]).unwrap()),
            prompt_embeds: Some(WireTensor::from_raw(
                TensorDtype::Bf16,
                vec![rows, hidden],
                vec![0; rows * hidden * 2],
            )),
            prompt_is_token_ids: mask,
            ..EngineCoreRequest::default()
        }
    }

    #[test]
    fn prompt_embeds_validate_accepts_pure_and_mixed() {
        prompt_embeds_request(2, 4, None).validate().unwrap();
        prompt_embeds_request(2, 4, Some(vec![true, false])).validate().unwrap();
    }

    #[test]
    fn prompt_embeds_validate_rejects_inconsistent_inputs() {
        let mut short_bytes = prompt_embeds_request(2, 4, None);
        short_bytes.prompt_embeds = Some(WireTensor::from_raw(
            TensorDtype::Bf16,
            vec![2, 4],
            vec![0; 15],
        ));
        let mut wrong_dtype = prompt_embeds_request(2, 4, None);
        wrong_dtype.prompt_embeds = Some(WireTensor::from_raw(
            TensorDtype::U8,
            vec![2, 4],
            vec![0; 8],
        ));
        let short_mask = prompt_embeds_request(2, 4, Some(vec![true]));
        let mut pure_with_ids = prompt_embeds_request(2, 4, None);
        pure_with_ids.prompt_token_ids = Some(WireNdArray::from_u32(vec![2], vec![7, 7]).unwrap());

        for request in [short_bytes, wrong_dtype, short_mask, pure_with_ids] {
            assert_matches!(request.validate(), Err(Error::InvalidPromptEmbeds { .. }));
        }
    }

    #[test]
    fn prompt_embeds_round_trip_through_aux_frame() {
        let payload: Vec<u8> = (0..1024).map(|i| i as u8).collect();
        let mut request = prompt_embeds_request(2, 256, Some(vec![true, false]));
        request.prompt_embeds = Some(WireTensor::from_raw(
            TensorDtype::Bf16,
            vec![2, 256],
            payload.clone(),
        ));
        let original = request.clone();

        let aux_frames = request.extract_aux_frames(AUX_FRAME_THRESHOLD);

        assert_eq!(aux_frames, vec![Bytes::from(payload)]);
        assert_eq!(
            request.prompt_embeds.as_ref().unwrap().data,
            WireArrayData::AuxIndex(1)
        );
        let frames = [Bytes::from(encode_msgpack(&request).unwrap())]
            .into_iter()
            .chain(aux_frames)
            .collect::<Vec<_>>();
        assert_eq!(EngineCoreRequest::from_frames(&frames).unwrap(), original);
    }

    #[test]
    fn prompt_embeds_submission_checks_every_engine_and_isolates_mixed_inputs() {
        let ready = EngineCoreReadyResponse {
            dtype: ModelDtype::BFloat16,
            prompt_embeds_size: Some(4),
            ..crate::mock_engine::default_ready_response()
        };
        let mut req = prompt_embeds_request(2, 4, Some(vec![true, false]));
        for width in [None, Some(8)] {
            let other = EngineCoreReadyResponse {
                prompt_embeds_size: width,
                ..ready.clone()
            };
            assert_matches!(
                req.prepare_for_submit([&ready, &other].into_iter()),
                Err(Error::InvalidPromptEmbeds { .. })
            );
        }
        req.block_hashes = Some(vec![BlockHash(vec![1])]);
        let mut second = req.clone();
        req.prepare_for_submit(std::iter::once(&ready)).unwrap();
        second.prepare_for_submit(std::iter::once(&ready)).unwrap();
        assert!(req.block_hashes.is_none());
        assert!(req.cache_salt.is_some());
        assert_ne!(req.cache_salt, second.cache_salt);
    }

    #[test]
    fn prompt_embeds_submission_normalizes_different_dtypes_before_hashing() {
        let ready = EngineCoreReadyResponse {
            dtype: ModelDtype::Float32,
            prompt_embeds_size: Some(1),
            ..crate::mock_engine::default_ready_response()
        };
        for (dtype, expected) in [(TensorDtype::F16, 1.0), (TensorDtype::Bf16, 0.0078125)] {
            let mut req = EngineCoreRequest {
                prompt_embeds: Some(WireTensor::from_raw(
                    dtype,
                    vec![1, 1],
                    0x3c00_u16.to_ne_bytes().to_vec(),
                )),
                cache_salt: Some("tenant".to_string()),
                block_hashes: Some(vec![BlockHash(vec![1])]),
                ..EngineCoreRequest::default()
            };
            req.prepare_for_submit([&ready].into_iter()).unwrap();

            let embeds = req.prompt_embeds.unwrap();
            assert_eq!(embeds.dtype, TensorDtype::F32);
            assert_eq!(embeds.to_f32_vec().unwrap(), vec![expected]);
            assert_eq!(req.cache_salt.as_deref(), Some("tenant"));
            assert!(req.block_hashes.is_none());
        }
    }

    #[test]
    fn prompt_embeds_submission_converts_float32_to_model_dtype() {
        let values = vec![1.5, -2.0];
        for (model_dtype, tensor_dtype) in [
            (ModelDtype::Float16, TensorDtype::F16),
            (ModelDtype::BFloat16, TensorDtype::Bf16),
        ] {
            let ready = EngineCoreReadyResponse {
                dtype: model_dtype,
                prompt_embeds_size: Some(2),
                ..crate::mock_engine::default_ready_response()
            };
            let mut req = EngineCoreRequest {
                prompt_embeds: Some(WireTensor::from_f32(vec![1, 2], values.clone()).unwrap()),
                ..EngineCoreRequest::default()
            };
            req.prepare_for_submit([&ready].into_iter()).unwrap();

            let embeds = req.prompt_embeds.unwrap();
            assert_eq!(embeds.dtype, tensor_dtype);
            assert_eq!(embeds.to_f32_vec().unwrap(), values);
        }
    }

    #[test]
    fn prompt_embeds_submission_rejects_disagreeing_engine_dtypes() {
        let ready = EngineCoreReadyResponse {
            dtype: ModelDtype::BFloat16,
            prompt_embeds_size: Some(4),
            ..crate::mock_engine::default_ready_response()
        };
        let other = EngineCoreReadyResponse {
            dtype: ModelDtype::Float16,
            ..ready.clone()
        };
        let mut req = prompt_embeds_request(2, 4, None);
        assert_matches!(
            req.prepare_for_submit([&ready, &other].into_iter()),
            Err(Error::InvalidPromptEmbeds { message }) if message == "engines disagree on model dtype"
        );
    }
}
