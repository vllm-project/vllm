// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use serde::Deserialize;
use uuid::Uuid;
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::kv_hints::KvHintsEnvelope;
use vllm_engine_core_client::protocol::lora::LoraRequest;
use vllm_engine_core_client::protocol::multimodal::MmFeatures;
use vllm_engine_core_client::protocol::request::{EngineCoreRequest, ReasoningParserKwargs};
use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;
use vllm_engine_core_client::protocol::tensor::WireTensor;

use crate::error::{Error, Result};
use crate::request_metrics::current_unix_timestamp_secs;

/// Tokenized decoder-only generate request accepted by [`crate::EngineCoreLlm`].
///
/// This is the first-stage Rust subset of the inputs that eventually flow into
/// Python `AsyncLLM.generate()`. The boundary is intentionally above
/// [`EngineCoreRequest`], but below higher-level text and multimodal
/// preprocessing.
///
/// Original Python API reference:
/// <https://github.com/vllm-project/vllm/blob/bc2c0c86efb28e77677a3cfb8687e976914a313a/vllm/engine/protocol.py#L67-L84>
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateRequest {
    /// Unique ID of the request.
    pub request_id: String,
    /// Token IDs of the prompt.
    pub prompt_token_ids: Vec<u32>,
    /// Sampling parameters forwarded to engine-core.
    pub sampling_params: EngineCoreSamplingParams,
    /// Optional multimodal inputs already prepared by `vllm-chat`.
    pub mm_inputs: Option<MmInputs>,
    /// Unix timestamp, in seconds, when this request arrived at the frontend.
    ///
    /// Stamped at the frontend entry, before render and tokenization, to match
    /// Python's renderer-entry arrival_time. When omitted, it is filled as a
    /// fallback before the request is sent to engine-core.
    pub arrival_time: Option<f64>,
    /// Optional salt used to partition prefix-cache entries for this request.
    pub cache_salt: Option<String>,
    /// Optional tracing headers to forward to engine-core and downstream
    /// observability hooks.
    pub trace_headers: Option<BTreeMap<String, String>>,
    /// Request scheduling priority. Lower values are scheduled earlier.
    pub priority: i32,
    /// Optional data-parallel rank override for routing this request.
    pub data_parallel_rank: Option<u32>,
    /// Stable session identity shared by related requests.
    pub session_id: Option<String>,
    /// Optional orchestrator-originated KV hints.
    pub kv_hints: Option<KvHintsEnvelope>,
    /// Optional reasoning-parser kwargs forwarded to engine-side structured
    /// output logic.
    pub reasoning_parser_kwargs: Option<ReasoningParserKwargs>,
    /// Optional engine reasoning-gate override.
    ///
    /// `Some(true)` means the submitted grammar covers reasoning from the first
    /// generated token.
    pub reasoning_ended: Option<bool>,
    /// Optional LoRA adapter request applied to this generation.
    pub lora_request: Option<LoraRequest>,
    /// Stop strings that the text layer above matches on the decoded output.
    ///
    /// [`crate::EngineCoreLlm`] ignores them: the text layer aborts the request
    /// on a match. A remote [`crate::Llm`] forwards them, so that the remote
    /// server, which decodes with the same tokenizer, ends the request itself
    /// on the same token instead of having the request cancelled.
    pub stop_strings: Option<StopStrings>,
    /// Prompt embeddings replacing some or all prompt positions. When set,
    /// `prompt_token_ids` holds one ID per position as supplied.
    pub prompt_embeds: Option<PromptEmbeds>,
}

/// Prompt embeddings for a request, one row per prompt position.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptEmbeds {
    /// Floating-point tensor of shape `[num_tokens, hidden_size]`, including
    /// rows that `is_token_ids` replaces with a token lookup. Accepts float32,
    /// float16 or bfloat16 and is converted to the model dtype on submission.
    pub tensor: WireTensor,
    /// Per-position mask: `true` takes the row from the token ID at that
    /// position. `None` means every row is an embedding.
    pub is_token_ids: Option<Vec<bool>>,
}

/// The form of [`MmInputs`] an [`crate::Llm`] takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmInputFormat {
    /// [`MmInputs::Features`], whose tensors are encoded in the engine's
    /// effective model dtype.
    Features { dtype: ModelDtype },
    /// [`MmInputs::Images`].
    Images,
}

#[cfg(any(test, feature = "test-util"))]
impl MmInputFormat {
    /// The format of a local engine, for tests that do not depend on its dtype.
    pub fn for_test() -> Self {
        Self::Features {
            dtype: ModelDtype::Float32,
        }
    }
}

/// The multimodal inputs of a request, whose placeholders are already expanded
/// in the prompt, in the form its [`crate::Llm`] takes.
#[derive(Debug, Clone, PartialEq)]
pub enum MmInputs {
    /// Preprocessed features, for an engine this process talks to.
    Features(MmFeatures),
    /// Encoded images, for a remote worker that preprocesses them itself.
    Images(Vec<EncodedImage>),
}

/// An encoded image whose placeholder takes up `[offset, offset + length)` of
/// the prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedImage {
    pub bytes: Bytes,
    /// The caller's own key for the image, which replaces `mm_hash`.
    pub uuid: Option<String>,
    /// The `content:` key the worker is to derive from `bytes`.
    pub mm_hash: String,
    pub offset: usize,
    pub length: usize,
}

/// Nonempty stop strings, with the decode option their matching depends on.
#[derive(Debug, Clone, PartialEq)]
pub struct StopStrings {
    /// The strings to stop at.
    pub strings: Vec<String>,
    /// Whether special tokens are left out of the decoded text that is matched.
    /// `None` leaves it to the default: the model's generation config, else
    /// `true`.
    pub skip_special_tokens: Option<bool>,
}

/// The internal engine-core request ID for an external request ID, with a
/// random suffix when randomized.
pub(crate) fn engine_request_id(external_request_id: &str, randomize: bool) -> String {
    if randomize {
        let random_suffix = Uuid::new_v4().simple().to_string();
        format!("{external_request_id}-{}", &random_suffix[..8])
    } else {
        external_request_id.to_string()
    }
}

#[derive(Debug)]
pub(crate) struct PreparedGenerateRequest {
    pub engine_request: EngineCoreRequest,
    /// The original prompt token IDs, also moved into the raw engine request.
    pub prompt_token_ids: Arc<[u32]>,
}

impl GenerateRequest {
    /// Validate and lower this request into the raw engine-core request format.
    pub(crate) fn prepare(self, randomize_request_id: bool) -> Result<PreparedGenerateRequest> {
        if self.prompt_token_ids.is_empty() {
            return Err(Error::EmptyPromptTokenIds {
                request_id: self.request_id,
            });
        }
        let GenerateRequest {
            request_id,
            prompt_token_ids,
            sampling_params,
            mm_inputs,
            arrival_time,
            cache_salt,
            trace_headers,
            priority,
            data_parallel_rank,
            session_id,
            kv_hints,
            reasoning_parser_kwargs,
            reasoning_ended,
            lora_request,
            // Matched by the text layer above, which aborts the request on a match.
            stop_strings: _,
            prompt_embeds,
        } = self;

        let mm_features = match mm_inputs {
            None => None,
            Some(MmInputs::Features(features)) => Some(features),
            Some(MmInputs::Images(_)) => {
                return Err(Error::Unsupported {
                    field: "encoded images",
                });
            }
        };

        if let Some(embeds) = &prompt_embeds
            && embeds.tensor.shape.first() != Some(&prompt_token_ids.len())
        {
            return Err(vllm_engine_core_client::Error::InvalidPromptEmbeds {
                message: "expected one embedding row per prompt position".to_string(),
            }
            .into());
        }
        let prompt_token_ids_arc: Arc<[u32]> = prompt_token_ids.as_slice().into();
        let (engine_prompt_token_ids, engine_prompt_embeds, prompt_is_token_ids) =
            match prompt_embeds {
                None => (Some(prompt_token_ids.into()), None, None),
                Some(PromptEmbeds {
                    tensor,
                    is_token_ids,
                }) => (
                    is_token_ids.is_some().then(|| prompt_token_ids.into()),
                    Some(tensor),
                    is_token_ids,
                ),
            };

        let external_request_id = request_id;
        let engine_request_id = engine_request_id(&external_request_id, randomize_request_id);
        Ok(PreparedGenerateRequest {
            prompt_token_ids: prompt_token_ids_arc,
            engine_request: EngineCoreRequest {
                request_id: engine_request_id,
                prompt_token_ids: engine_prompt_token_ids,
                mm_features,
                sampling_params: Some(sampling_params),
                pooling_params: None,
                arrival_time: arrival_time.unwrap_or_else(current_unix_timestamp_secs),
                lora_request,
                cache_salt,
                data_parallel_rank,
                prompt_embeds: engine_prompt_embeds,
                prompt_is_token_ids,
                client_index: 0,
                current_wave: 0,
                priority,
                trace_headers,
                resumable: false,
                session_id,
                kv_hints,
                external_req_id: Some(external_request_id),
                reasoning_ended,
                reasoning_parser_kwargs,
                abort_immediately: false,
                // Computed by the engine-core client, which knows the engine's
                // prefix hash config.
                block_hashes: None,
            },
        })
    }
}

/// The remote-prefill fields of `kv_transfer_params` read by the frontend.
///
/// The prefiller's scheduler fills `remote_prefill_cached_tokens` next to
/// `do_remote_prefill` in the parameters it returns, which the P/D proxy then
/// forwards to the decoder.
#[derive(Deserialize)]
struct RemotePrefillParams {
    #[serde(default)]
    do_remote_prefill: bool,
    remote_prefill_cached_tokens: Option<usize>,
}

impl PreparedGenerateRequest {
    /// Return the prefiller's cache hits when this is the decode side of a
    /// P/D request, so response usage reports them instead of the transferred
    /// KV that the decoder counts as cached.
    pub fn remote_prefill_cached_tokens(&self) -> Option<usize> {
        let params = (self.engine_request.sampling_params.as_ref()?.extra_args.as_ref()?)
            .get("kv_transfer_params")?;
        let params = RemotePrefillParams::deserialize(params).ok()?;
        if params.do_remote_prefill {
            params.remote_prefill_cached_tokens
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::collections::BTreeMap;

    use serde_json::json;
    use vllm_engine_core_client::protocol::dtype::TensorDtype;
    use vllm_engine_core_client::protocol::kv_hints::{KvHintAction, KvHintsEnvelope};
    use vllm_engine_core_client::protocol::request::ReasoningParserKwargs;
    use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;
    use vllm_engine_core_client::protocol::tensor::WireTensor;
    use vllm_engine_core_client::test_utils::decode_prompt_token_ids;

    use super::{GenerateRequest, MmInputs, PromptEmbeds};
    use crate::error::Error;

    fn sample_request() -> GenerateRequest {
        GenerateRequest {
            request_id: "req-1".to_string(),
            prompt_token_ids: vec![11, 22, 33],
            sampling_params: EngineCoreSamplingParams::for_test(),
            mm_inputs: None,
            arrival_time: Some(42.5),
            cache_salt: Some("salt".to_string()),
            trace_headers: Some(BTreeMap::from([(
                "x-trace-id".to_string(),
                "abc".to_string(),
            )])),
            priority: 3,
            data_parallel_rank: Some(2),
            session_id: Some("session-1".to_string()),
            kv_hints: Some(KvHintsEnvelope {
                protocol_version: "0.1".to_string(),
                message_id: "msg-1".to_string(),
                actions: vec![KvHintAction {
                    action_id: "action-1".to_string(),
                    action_type: "example.action".to_string(),
                    action_version: "1.0".to_string(),
                    payload: BTreeMap::new(),
                }],
            }),
            reasoning_parser_kwargs: Some(ReasoningParserKwargs {
                chat_template_kwargs: [(
                    "chat_template_kwargs".to_string(),
                    serde_json::json!({
                        "enable_thinking": true,
                    }),
                )]
                .into(),
            }),
            reasoning_ended: None,
            lora_request: None,
            stop_strings: None,
            prompt_embeds: None,
        }
    }

    #[test]
    fn prepare_builds_engine_core_request() {
        let prepared = sample_request().prepare(true).unwrap();

        assert_eq!(&*prepared.prompt_token_ids, &[11, 22, 33]);

        let request = prepared.engine_request;
        assert_eq!(request.external_req_id.as_deref(), Some("req-1"));
        assert!(request.request_id.starts_with("req-1-"));
        assert_ne!(request.request_id, "req-1");
        assert_eq!(
            decode_prompt_token_ids(&request).as_deref(),
            Some(&[11, 22, 33][..])
        );
        assert_eq!(request.arrival_time, 42.5);
        assert_eq!(request.cache_salt.as_deref(), Some("salt"));
        assert_eq!(request.data_parallel_rank, Some(2));
        assert_eq!(request.session_id.as_deref(), Some("session-1"));
        assert_eq!(
            request.kv_hints.as_ref().map(|hints| hints.message_id.as_str()),
            Some("msg-1")
        );
        assert_eq!(
            request.trace_headers,
            Some(BTreeMap::from([(
                "x-trace-id".to_string(),
                "abc".to_string(),
            )]))
        );
        assert_eq!(request.reasoning_ended, None);
        assert_eq!(
            request
                .reasoning_parser_kwargs
                .as_ref()
                .and_then(|kwargs| kwargs.chat_template_kwargs.get("chat_template_kwargs")),
            Some(&serde_json::json!({
                "enable_thinking": true
            }))
        );
    }

    #[test]
    fn prepare_rejects_empty_prompt_tokens() {
        let mut request = sample_request();
        request.prompt_token_ids.clear();

        let error = request.prepare(true).unwrap_err();
        assert_matches!(
            error,
            Error::EmptyPromptTokenIds { request_id } if request_id == "req-1"
        );
    }

    #[test]
    fn prepare_can_preserve_external_request_id() {
        let prepared = sample_request().prepare(false).unwrap();

        let request = prepared.engine_request;
        assert_eq!(request.external_req_id.as_deref(), Some("req-1"));
        assert_eq!(request.request_id, "req-1");
    }

    #[test]
    fn prepare_forwards_multimodal_features() {
        let mut request = sample_request();
        request.mm_inputs = Some(MmInputs::Features(Vec::new()));

        let prepared = request.prepare(false).unwrap();

        assert_eq!(prepared.engine_request.mm_features, Some(Vec::new()));
    }

    #[test]
    fn remote_prefill_cached_tokens_requires_remote_prefill() {
        let cases = [
            (
                "positive",
                Some(json!({"do_remote_prefill": true, "remote_prefill_cached_tokens": 5})),
                Some(5),
            ),
            (
                "zero",
                Some(json!({"do_remote_prefill": true, "remote_prefill_cached_tokens": 0})),
                Some(0),
            ),
            (
                "missing_count",
                Some(json!({"do_remote_prefill": true})),
                None,
            ),
            (
                "false_flag",
                Some(json!({"do_remote_prefill": false, "remote_prefill_cached_tokens": 5})),
                None,
            ),
            (
                "missing_flag",
                Some(json!({"remote_prefill_cached_tokens": 5})),
                None,
            ),
            ("no_kv_transfer_params", None, None),
        ];
        for (name, kv_transfer_params, expected) in cases {
            let mut request = sample_request();
            request.sampling_params.extra_args = kv_transfer_params
                .map(|params| [("kv_transfer_params".to_string(), params)].into());
            let actual = request.prepare(false).unwrap().remote_prefill_cached_tokens();
            assert_eq!(actual, expected, "{name}");
        }
    }

    fn prompt_embeds_request(is_token_ids: Option<Vec<bool>>) -> GenerateRequest {
        GenerateRequest {
            prompt_token_ids: vec![5, 6],
            prompt_embeds: Some(PromptEmbeds {
                tensor: WireTensor::from_raw(TensorDtype::F32, vec![2, 4], vec![0; 32]),
                is_token_ids,
            }),
            cache_salt: Some("tenant".to_string()),
            ..sample_request()
        }
    }

    #[test]
    fn prepare_pure_embeds_sends_embeddings_without_token_ids() {
        let request = prompt_embeds_request(None).prepare(false).unwrap().engine_request;

        assert_eq!(request.prompt_token_ids, None);
        assert_eq!(request.prompt_is_token_ids, None);
        let embeds = request.prompt_embeds.unwrap();
        assert_eq!(embeds.shape, vec![2, 4]);
        assert_eq!(embeds.dtype, TensorDtype::F32);
        assert_eq!(request.cache_salt.as_deref(), Some("tenant"));
    }

    #[test]
    fn prepare_mixed_embeds_keeps_token_ids_and_mask() {
        let prepared = prompt_embeds_request(Some(vec![true, false])).prepare(false).unwrap();
        assert_eq!(&*prepared.prompt_token_ids, &[5, 6]);

        let request = prepared.engine_request;
        assert_eq!(
            decode_prompt_token_ids(&request).as_deref(),
            Some(&[5, 6][..])
        );
        assert_eq!(request.prompt_is_token_ids, Some(vec![true, false]));
        assert_eq!(request.prompt_embeds.unwrap().dtype, TensorDtype::F32);
    }

    #[test]
    fn prepare_rejects_pure_embeds_with_wrong_prompt_length() {
        let mut request = prompt_embeds_request(None);
        request.prompt_token_ids.pop();
        assert_matches!(
            request.prepare(false),
            Err(Error::EngineCoreClient(
                vllm_engine_core_client::Error::InvalidPromptEmbeds { .. }
            ))
        );
    }
}
