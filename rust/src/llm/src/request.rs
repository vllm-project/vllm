// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::Deserialize;
use uuid::Uuid;
use vllm_engine_core_client::EngineCoreClient;
use vllm_engine_core_client::protocol::handshake::PrefixHashConfig;
use vllm_engine_core_client::protocol::kv_hints::KvHintsEnvelope;
use vllm_engine_core_client::protocol::lora::LoraRequest;
use vllm_engine_core_client::protocol::multimodal::MmFeatures;
use vllm_engine_core_client::protocol::request::{
    BlockHash, EngineCoreRequest, ReasoningParserKwargs,
};
use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;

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
    /// Optional multimodal features already prepared by `vllm-chat`.
    pub mm_features: Option<MmFeatures>,
    /// Unix timestamp, in seconds, when this request arrived at the frontend.
    ///
    /// Stamped at the frontend entry, before render and tokenization, to match
    /// Python's renderer-entry arrival_time. When omitted, it is filled as a
    /// fallback before the request is sent to engine-core.
    pub arrival_time: Option<f64>,
    /// Optional salt used to partition prefix-cache entries for this request.
    pub cache_salt: Option<String>,
    /// Hashes computed in-process by [`crate::Llm::hash_prompt`]. A local
    /// engine reuses them only if its configuration and the prompt match.
    pub block_hashes: Option<PromptBlockHashes>,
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
}

/// Prompt hashes tied to the inputs and engine configuration used to compute them.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptBlockHashes {
    hashes: Vec<BlockHash>,
    config: PrefixHashConfig,
    token_ids: Vec<u32>,
    cache_salt: Option<String>,
    lora: Option<LoraRequest>,
}

impl PromptBlockHashes {
    /// Return full-block hashes for prefix matching before submission.
    pub fn as_slice(&self) -> &[BlockHash] {
        &self.hashes
    }

    pub(crate) fn compute(client: &EngineCoreClient, request: &GenerateRequest) -> Option<Self> {
        if !request.is_token_only() {
            return None;
        }
        let config = client.prefix_hash_config()?.clone();
        let hashes = client.hash_prompt_tokens(
            &request.prompt_token_ids,
            request.cache_salt.as_deref(),
            request.lora_request.as_ref(),
        )?;
        Some(Self {
            hashes,
            config,
            token_ids: request.prompt_token_ids.clone(),
            cache_salt: request.cache_salt.clone(),
            lora: request.lora_request.clone(),
        })
    }

    fn into_compatible_hashes(
        self,
        request: &GenerateRequest,
        config: Option<&PrefixHashConfig>,
    ) -> Option<Vec<BlockHash>> {
        (config == Some(&self.config)
            && request.is_token_only()
            && self.token_ids == request.prompt_token_ids
            && self.cache_salt == request.cache_salt
            && self.lora == request.lora_request)
            .then_some(self.hashes)
    }
}

#[derive(Debug)]
pub(crate) struct PreparedGenerateRequest {
    pub engine_request: EngineCoreRequest,
    /// The original prompt token IDs, also moved into the raw engine request.
    pub prompt_token_ids: Arc<[u32]>,
}

impl GenerateRequest {
    fn is_token_only(&self) -> bool {
        self.mm_features.as_ref().is_none_or(Vec::is_empty)
    }

    /// Validate and lower this request into the raw engine-core request format.
    pub(crate) fn prepare(
        mut self,
        randomize_request_id: bool,
        hash_config: Option<&PrefixHashConfig>,
    ) -> Result<PreparedGenerateRequest> {
        if self.prompt_token_ids.is_empty() {
            return Err(Error::EmptyPromptTokenIds {
                request_id: self.request_id,
            });
        }
        let block_hashes = self
            .block_hashes
            .take()
            .and_then(|hashes| hashes.into_compatible_hashes(&self, hash_config));
        let GenerateRequest {
            request_id,
            prompt_token_ids,
            sampling_params,
            mm_features,
            arrival_time,
            cache_salt,
            block_hashes: _,
            trace_headers,
            priority,
            data_parallel_rank,
            session_id,
            kv_hints,
            reasoning_parser_kwargs,
            reasoning_ended,
            lora_request,
        } = self;

        let external_request_id = request_id;
        let engine_request_id = if randomize_request_id {
            let random_suffix = Uuid::new_v4().simple().to_string();
            format!("{external_request_id}-{}", &random_suffix[..8])
        } else {
            external_request_id.clone()
        };
        Ok(PreparedGenerateRequest {
            prompt_token_ids: prompt_token_ids.as_slice().into(),
            engine_request: EngineCoreRequest {
                request_id: engine_request_id,
                prompt_token_ids: Some(prompt_token_ids.into()),
                mm_features,
                sampling_params: Some(sampling_params),
                pooling_params: None,
                arrival_time: arrival_time.unwrap_or_else(current_unix_timestamp_secs),
                lora_request,
                cache_salt,
                data_parallel_rank,
                prompt_embeds: None,
                prompt_is_token_ids: None,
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
                block_hashes,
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
    use std::collections::BTreeMap;

    use serde_json::json;
    use vllm_engine_core_client::protocol::handshake::PrefixHashConfig;
    use vllm_engine_core_client::protocol::kv_hints::{KvHintAction, KvHintsEnvelope};
    use vllm_engine_core_client::protocol::lora::LoraRequest;
    use vllm_engine_core_client::protocol::request::{BlockHash, ReasoningParserKwargs};
    use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;
    use vllm_engine_core_client::test_utils::decode_prompt_token_ids;

    use super::{GenerateRequest, PromptBlockHashes};
    use crate::error::Error;

    fn sample_request() -> GenerateRequest {
        GenerateRequest {
            request_id: "req-1".to_string(),
            prompt_token_ids: vec![11, 22, 33],
            sampling_params: EngineCoreSamplingParams::for_test(),
            mm_features: None,
            arrival_time: Some(42.5),
            cache_salt: Some("salt".to_string()),
            block_hashes: None,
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
        }
    }

    #[test]
    fn prepare_builds_engine_core_request() {
        let prepared = sample_request().prepare(true, None).unwrap();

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

        let error = request.prepare(true, None).unwrap_err();
        assert!(matches!(
            error,
            Error::EmptyPromptTokenIds { request_id } if request_id == "req-1"
        ));
    }

    #[test]
    fn prepare_can_preserve_external_request_id() {
        let prepared = sample_request().prepare(false, None).unwrap();

        let request = prepared.engine_request;
        assert_eq!(request.external_req_id.as_deref(), Some("req-1"));
        assert_eq!(request.request_id, "req-1");
    }

    #[test]
    fn prepare_forwards_multimodal_features() {
        let mut request = sample_request();
        request.mm_features = Some(Vec::new());

        let prepared = request.prepare(false, None).unwrap();

        assert_eq!(prepared.engine_request.mm_features, Some(Vec::new()));
    }

    #[test]
    fn prepare_reuses_hashes_only_for_matching_input_and_config() {
        let mut request = sample_request();
        let config = PrefixHashConfig {
            hash_algo: "sha256_cbor".to_owned(),
            hash_block_size: 2,
            none_hash: BlockHash(vec![0; 32]),
            num_lookahead_tokens: 0,
        };
        let hashes = vec![BlockHash(vec![1; 32])];
        request.block_hashes = Some(PromptBlockHashes {
            hashes: hashes.clone(),
            config: config.clone(),
            token_ids: request.prompt_token_ids.clone(),
            cache_salt: request.cache_salt.clone(),
            lora: None,
        });

        let mismatched_config = PrefixHashConfig {
            hash_block_size: 4,
            ..config.clone()
        };
        let changed_salt = GenerateRequest {
            cache_salt: None,
            ..request.clone()
        };
        let changed_tokens = GenerateRequest {
            prompt_token_ids: vec![11, 33, 22],
            ..request.clone()
        };
        let changed_lora = GenerateRequest {
            lora_request: Some(LoraRequest {
                lora_name: "adapter".to_owned(),
                lora_int_id: 1,
                lora_path: "adapter-path".to_owned(),
                base_model_name: None,
                load_inplace: false,
                is_3d_lora_weight: false,
            }),
            ..request.clone()
        };
        for (request, config) in [
            (request.clone(), None),
            (request.clone(), Some(&mismatched_config)),
            (changed_salt, Some(&config)),
            (changed_tokens, Some(&config)),
            (changed_lora, Some(&config)),
        ] {
            let prepared = request.prepare(false, config).unwrap();
            assert_eq!(prepared.engine_request.block_hashes, None);
        }

        // Selecting another rank does not change the hash inputs.
        request.data_parallel_rank = Some(3);
        let prepared = request.prepare(false, Some(&config)).unwrap();
        assert_eq!(prepared.engine_request.block_hashes, Some(hashes));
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
            let actual = request.prepare(false, None).unwrap().remote_prefill_cached_tokens();
            assert_eq!(actual, expected, "{name}");
        }
    }
}
