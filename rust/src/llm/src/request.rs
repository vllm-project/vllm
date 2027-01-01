// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use serde::Deserialize;
use uuid::Uuid;
use vllm_engine_core_client::protocol::dtype::{ModelDtype, TensorDtype};
use vllm_engine_core_client::protocol::kv_hints::KvHintsEnvelope;
use vllm_engine_core_client::protocol::lora::LoraRequest;
use vllm_engine_core_client::protocol::multimodal::MmFeatures;
use vllm_engine_core_client::protocol::request::{EngineCoreRequest, ReasoningParserKwargs};
use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;
use vllm_engine_core_client::protocol::tensor::WireTensor;

use crate::error::{Error, Result};
use crate::output::PromptContext;
use crate::request_metrics::current_unix_timestamp_secs;

/// Decoder-only generate request accepted by [`crate::EngineCoreLlm`].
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
    pub prompt: GeneratePrompt,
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
}

/// A prompt ready for generation without tokenization.
#[derive(Debug, Clone, PartialEq)]
pub enum GeneratePrompt {
    TokenIds(Vec<u32>),
    Embeddings(PromptEmbeds),
}

impl GeneratePrompt {
    pub fn num_tokens(&self) -> usize {
        match self {
            Self::TokenIds(ids) => ids.len(),
            Self::Embeddings(embeds) => embeds.num_tokens(),
        }
    }

    /// IDs sent to the engine, including canonical zeros at mixed embedding rows.
    pub fn token_ids(&self) -> Option<&[u32]> {
        match self {
            Self::TokenIds(ids) => Some(ids),
            Self::Embeddings(embeds) => embeds.token_ids(),
        }
    }
}

/// Prompt embeddings for a request, one row per prompt position.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptEmbeds {
    /// Dense `[num_tokens, hidden_size]` tensor. Rows where `lookup.is_token_ids`
    /// is true are ignored in favor of token lookups. Accepts float32, float16
    /// or bfloat16 and is converted to the model dtype on submission.
    tensor: WireTensor,
    lookup: Option<TokenLookup>,
}

#[derive(Debug, Clone, PartialEq)]
struct TokenLookup {
    token_ids: Vec<u32>,
    is_token_ids: Vec<bool>,
}

impl PromptEmbeds {
    pub fn pure(tensor: WireTensor) -> vllm_engine_core_client::Result<Self> {
        Self::new(tensor, None)
    }

    /// `is_token_ids` selects the rows that take their embedding from a token ID.
    pub fn mixed(
        tensor: WireTensor,
        token_ids: Vec<u32>,
        is_token_ids: Vec<bool>,
    ) -> vllm_engine_core_client::Result<Self> {
        Self::new(
            tensor,
            Some(TokenLookup {
                token_ids,
                is_token_ids,
            }),
        )
    }

    fn new(
        tensor: WireTensor,
        mut lookup: Option<TokenLookup>,
    ) -> vllm_engine_core_client::Result<Self> {
        let [rows, width] = tensor.shape[..] else {
            return Err(invalid_prompt_embeds("expected a rank-2 tensor"));
        };
        if rows == 0 || width == 0 || u32::try_from(rows).is_err() {
            return Err(invalid_prompt_embeds("invalid embedding dimensions"));
        }
        if !matches!(
            tensor.dtype,
            TensorDtype::F32 | TensorDtype::F16 | TensorDtype::Bf16
        ) {
            return Err(invalid_prompt_embeds(
                "embeddings must be float32, float16 or bfloat16",
            ));
        }
        tensor.validate_inline().map_err(invalid_prompt_embeds)?;
        if let Some(TokenLookup {
            token_ids,
            is_token_ids,
        }) = &mut lookup
        {
            if token_ids.len() != rows
                || is_token_ids.len() != rows
                || !is_token_ids.contains(&false)
            {
                return Err(invalid_prompt_embeds(
                    "token IDs and mask must have one entry per row, with at least one embedding row",
                ));
            }
            for (id, &is_token) in token_ids.iter_mut().zip(is_token_ids.iter()) {
                if !is_token {
                    *id = 0;
                }
            }
        }
        Ok(Self { tensor, lookup })
    }

    pub fn num_tokens(&self) -> usize {
        self.tensor.shape[0]
    }

    pub fn token_ids(&self) -> Option<&[u32]> {
        self.lookup.as_ref().map(|lookup| lookup.token_ids.as_slice())
    }
}

fn invalid_prompt_embeds(message: impl Into<String>) -> vllm_engine_core_client::Error {
    vllm_engine_core_client::Error::InvalidPromptEmbeds {
        message: message.into(),
    }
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
    pub prompt_context: PromptContext,
}

impl GenerateRequest {
    /// Validate and lower this request into the raw engine-core request format.
    pub(crate) fn prepare(self, randomize_request_id: bool) -> Result<PreparedGenerateRequest> {
        let GenerateRequest {
            request_id,
            prompt,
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
        } = self;

        let (prompt_context, prompt_token_ids, prompt_embeds, prompt_is_token_ids) = match prompt {
            GeneratePrompt::TokenIds(ids) => {
                if ids.is_empty() {
                    return Err(Error::EmptyPromptTokenIds { request_id });
                }
                (
                    PromptContext::TokenIds(ids.as_slice().into()),
                    Some(ids.into()),
                    None,
                    None,
                )
            }
            GeneratePrompt::Embeddings(embeds) => {
                if mm_inputs.is_some() {
                    return Err(invalid_prompt_embeds("multimodal inputs are not supported").into());
                }
                if sampling_params.prompt_logprobs.is_some()
                    || sampling_params.prompt_logprob_token_ids.is_some()
                    || sampling_params.prompt_logprob_start.is_some()
                {
                    return Err(invalid_prompt_embeds("prompt logprobs are not supported").into());
                }
                let num_tokens = embeds.num_tokens();
                let (ids, mask, decode_suffix) = match embeds.lookup {
                    Some(TokenLookup {
                        token_ids,
                        is_token_ids,
                    }) => {
                        let start = is_token_ids
                            .iter()
                            .rposition(|&is_token| !is_token)
                            .map_or(0, |i| i + 1);
                        let decode_suffix = Arc::from(&token_ids[start..]);
                        (Some(token_ids.into()), Some(is_token_ids), decode_suffix)
                    }
                    None => (None, None, Arc::default()),
                };
                (
                    PromptContext::Embeddings {
                        num_tokens,
                        decode_suffix,
                    },
                    ids,
                    Some(embeds.tensor),
                    mask,
                )
            }
        };

        let mm_features = match mm_inputs {
            None => None,
            Some(MmInputs::Features(features)) => Some(features),
            Some(MmInputs::Images(_)) => {
                return Err(Error::Unsupported {
                    field: "encoded images",
                });
            }
        };

        let external_request_id = request_id;
        let engine_request_id = engine_request_id(&external_request_id, randomize_request_id);
        Ok(PreparedGenerateRequest {
            prompt_context,
            engine_request: EngineCoreRequest {
                request_id: engine_request_id,
                prompt_token_ids,
                mm_features,
                sampling_params: Some(sampling_params),
                pooling_params: None,
                arrival_time: arrival_time.unwrap_or_else(current_unix_timestamp_secs),
                lora_request,
                cache_salt,
                data_parallel_rank,
                prompt_embeds,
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

    use super::{GeneratePrompt, GenerateRequest, MmInputs, PromptEmbeds};
    use crate::error::Error;

    fn sample_request() -> GenerateRequest {
        GenerateRequest {
            request_id: "req-1".to_string(),
            prompt: GeneratePrompt::TokenIds(vec![11, 22, 33]),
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
        }
    }

    #[test]
    fn prepare_builds_engine_core_request() {
        let prepared = sample_request().prepare(true).unwrap();

        assert_eq!(prepared.prompt_context.decode_ids(), &[11, 22, 33]);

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
        request.prompt = GeneratePrompt::TokenIds(Vec::new());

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

    fn prompt_embeds_tensor() -> WireTensor {
        WireTensor::from_raw(TensorDtype::F32, vec![2, 4], vec![0; 32])
    }

    fn prompt_embeds_request(embeds: PromptEmbeds) -> GenerateRequest {
        GenerateRequest {
            prompt: GeneratePrompt::Embeddings(embeds),
            cache_salt: Some("tenant".to_string()),
            ..sample_request()
        }
    }

    #[test]
    fn prepare_pure_embeds_sends_embeddings_without_token_ids() {
        let embeds = PromptEmbeds::pure(prompt_embeds_tensor()).unwrap();
        let prepared = prompt_embeds_request(embeds).prepare(false).unwrap();
        assert_eq!(prepared.prompt_context.num_tokens(), 2);
        assert!(prepared.prompt_context.token_ids().is_none());
        assert!(prepared.prompt_context.decode_ids().is_empty());

        let request = prepared.engine_request;
        assert_eq!(request.prompt_token_ids, None);
        assert_eq!(request.prompt_is_token_ids, None);
        let embeds = request.prompt_embeds.unwrap();
        assert_eq!(embeds.shape, vec![2, 4]);
        assert_eq!(embeds.dtype, TensorDtype::F32);
        assert_eq!(request.cache_salt.as_deref(), Some("tenant"));
    }

    #[test]
    fn prepare_mixed_embeds_keeps_engine_alignment_and_decodes_only_the_suffix() {
        for (mask, wire_ids, suffix) in [
            (vec![true, false], vec![5, 0], vec![]),
            (vec![false, true], vec![0, 6], vec![6]),
            (vec![false, false], vec![0, 0], vec![]),
        ] {
            let embeds =
                PromptEmbeds::mixed(prompt_embeds_tensor(), vec![5, 6], mask.clone()).unwrap();
            let prepared = prompt_embeds_request(embeds).prepare(false).unwrap();
            assert_eq!(prepared.prompt_context.num_tokens(), 2);
            assert!(prepared.prompt_context.token_ids().is_none());
            assert_eq!(prepared.prompt_context.decode_ids(), suffix);
            let request = prepared.engine_request;
            assert_eq!(decode_prompt_token_ids(&request), Some(wire_ids));
            assert_eq!(request.prompt_is_token_ids, Some(mask));
            assert_eq!(request.prompt_embeds.unwrap().dtype, TensorDtype::F32);
        }
    }

    #[test]
    fn prompt_embeds_rejects_invalid_tensor_and_lookup() {
        for result in [
            PromptEmbeds::pure(WireTensor::from_raw(TensorDtype::F32, vec![], vec![0; 4])),
            PromptEmbeds::pure(WireTensor::from_raw(TensorDtype::F32, vec![0, 4], vec![])),
            PromptEmbeds::pure(WireTensor::from_raw(TensorDtype::F32, vec![2, 4], vec![])),
            PromptEmbeds::pure(WireTensor::from_raw(
                TensorDtype::U32,
                vec![2, 4],
                vec![0; 32],
            )),
            PromptEmbeds::mixed(prompt_embeds_tensor(), vec![5], vec![false, true]),
            PromptEmbeds::mixed(prompt_embeds_tensor(), vec![5, 6], vec![false]),
            PromptEmbeds::mixed(prompt_embeds_tensor(), vec![5, 6], vec![true, true]),
        ] {
            assert_matches!(
                result,
                Err(vllm_engine_core_client::Error::InvalidPromptEmbeds { .. })
            );
        }
    }

    #[test]
    fn prepare_embeds_rejects_prompt_logprobs_and_media() {
        let embeds = PromptEmbeds::pure(prompt_embeds_tensor()).unwrap();
        let mut media = prompt_embeds_request(embeds.clone());
        media.mm_inputs = Some(MmInputs::Features(vec![]));
        let mut logprobs = prompt_embeds_request(embeds);
        logprobs.sampling_params.prompt_logprobs = Some(1);
        for request in [media, logprobs] {
            assert_matches!(
                request.prepare(false),
                Err(Error::EngineCoreClient(
                    vllm_engine_core_client::Error::InvalidPromptEmbeds { .. }
                ))
            );
        }
    }
}
