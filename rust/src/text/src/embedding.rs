// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;

use vllm_engine_core_client::protocol::lora::LoraRequest;
use vllm_llm::{EncodeOutput, EncodeRequest, PoolingParams as LlmPoolingParams, PoolingTask};

use crate::error::{Error, Result};
use crate::lower::token_ids::validate_prompt_token_ids;
use crate::request::validate_cache_salt;
use crate::{Prompt, PromptTruncation, TextLlm, TextRequestProcessor};

#[derive(Debug, thiserror::Error)]
pub enum EmbeddingError {
    #[error(
        "embedding request `{request_id}` expected a rank-1 pooling tensor, got shape {shape:?}"
    )]
    OutputRank {
        request_id: String,
        shape: Vec<usize>,
    },
}

/// User-facing parameters for one embedding operation.
///
/// Original Python definitions:
/// <https://github.com/vllm-project/vllm/blob/6ec92bcbc8/vllm/pooling_params.py>
/// <https://github.com/vllm-project/vllm/blob/6ec92bcbc8/vllm/config/pooler.py>
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmbeddingParams {
    /// Reduce the dimensions of embeddings when the model supports
    /// Matryoshka representation.
    /// `None` lets engine-core resolve the model's default.
    pub dimensions: Option<u32>,
    /// Whether to apply activation function to the pooler outputs.
    /// `None` uses the pooler's default, which is `true` in most cases.
    pub use_activation: Option<bool>,
}

/// One prompt-level embedding request accepted by [`crate::TextLlm`].
///
/// Original Python request fields:
/// <https://github.com/vllm-project/vllm/blob/6ec92bcbc8/vllm/entrypoints/pooling/base/protocol.py>
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingRequest {
    /// Request ID used throughout inference and returned in the response.
    pub request_id: String,
    /// Prompt text or pre-tokenized prompt IDs.
    pub prompt: Prompt,
    /// Embedding parameters forwarded to engine-core for model-aware resolution.
    pub params: EmbeddingParams,
    /// Optional typed prompt-truncation policy.
    pub prompt_truncation: Option<PromptTruncation>,
    /// Whether to add special tokens, such as BOS, to the prompt during
    /// tokenization.
    pub add_special_tokens: bool,
    /// Request scheduling priority. Lower values are handled earlier. A
    /// nonzero priority requires priority scheduling in the served model.
    pub priority: i32,
    /// Random salt used to isolate prefix-cache entries across users. The
    /// value should remain protected from third parties and carry enough
    /// entropy to prevent prompt guessing.
    pub cache_salt: Option<String>,
    /// Optional tracing headers forwarded to engine-core.
    pub trace_headers: Option<BTreeMap<String, String>>,
    /// Override data-parallel rank routing.
    pub data_parallel_rank: Option<u32>,
    /// Stable session identity shared by related requests.
    pub session_id: Option<String>,
    /// LoRA adapter selected for this request.
    pub lora_request: Option<LoraRequest>,
    /// Wall-clock unix timestamp when this request arrived at the frontend.
    pub arrival_time: Option<f64>,
}

impl EmbeddingRequest {
    /// Return one minimal request fixture for tests.
    pub fn for_test() -> Self {
        Self {
            request_id: "test-embedding".to_string(),
            prompt: Prompt::Text("test".to_string()),
            params: EmbeddingParams::default(),
            prompt_truncation: None,
            add_special_tokens: true,
            priority: 0,
            cache_salt: None,
            trace_headers: None,
            data_parallel_rank: None,
            session_id: None,
            lora_request: None,
            arrival_time: None,
        }
    }
}

/// Final embedding result for one prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingOutput {
    /// Stable caller-supplied request ID.
    pub request_id: String,
    /// Token IDs submitted to the pooling model after truncation.
    pub prompt_token_ids: Vec<u32>,
    /// Rank-1 embedding vector.
    pub embedding: Vec<f32>,
    /// Number of prompt tokens served from cache.
    pub cached_token_count: usize,
}

impl EmbeddingOutput {
    fn from_encode(output: EncodeOutput) -> Result<Self> {
        if output.output.shape.len() != 1 {
            return Err(EmbeddingError::OutputRank {
                request_id: output.request_id,
                shape: output.output.shape,
            }
            .into());
        }

        Ok(Self {
            request_id: output.request_id,
            prompt_token_ids: output.prompt_token_ids,
            embedding: output.output.data,
            cached_token_count: output.cached_token_count,
        })
    }
}

impl TextRequestProcessor {
    /// Tokenize, validate, and lower one prompt-level embedding request.
    ///
    /// Engine-core resolves the model's pooler defaults and validates the
    /// pooling parameters against them.
    pub fn prepare_embedding(&self, request: EmbeddingRequest) -> Result<EncodeRequest> {
        let EmbeddingRequest {
            request_id,
            prompt,
            params,
            prompt_truncation,
            add_special_tokens,
            priority,
            cache_salt,
            trace_headers,
            data_parallel_rank,
            session_id,
            lora_request,
            arrival_time,
        } = request;
        if let Some(salt) = cache_salt.as_deref() {
            validate_cache_salt(salt)?;
        }
        let arrival_time = arrival_time.unwrap_or_else(vllm_llm::current_unix_timestamp_secs);
        // Like Python, truncation follows the configured limit even above
        // `max_model_len`, and a prompt still longer than that is rejected.
        let max_embed_len = self.max_embed_len.unwrap_or(self.max_model_len);

        let (mut prompt_token_ids, special_tokens_mask) =
            self.tokenize_prompt(prompt, add_special_tokens, prompt_truncation.is_some())?;
        if let Some(prompt_truncation) = prompt_truncation {
            prompt_truncation.apply_for_pooling(
                &mut prompt_token_ids,
                special_tokens_mask.as_deref(),
                max_embed_len,
            )?;
        }
        if prompt_token_ids.is_empty() {
            return Err(Error::EmptyPromptTokenIds { request_id });
        }
        let max_input_tokens = max_embed_len.min(self.max_model_len);
        if prompt_token_ids.len() > max_input_tokens as usize {
            return Err(Error::PromptTooLong {
                max_model_len: max_input_tokens,
                prompt_len: prompt_token_ids.len() as u32,
            });
        }
        validate_prompt_token_ids(&prompt_token_ids, false, &self.sampling_limits())?;

        Ok(EncodeRequest {
            request_id,
            prompt_token_ids,
            task: PoolingTask::Embed,
            pooling_params: LlmPoolingParams {
                use_activation: params.use_activation,
                dimensions: params.dimensions,
                step_tag_id: None,
                returned_token_ids: None,
            },
            arrival_time: Some(arrival_time),
            cache_salt,
            trace_headers,
            priority,
            data_parallel_rank,
            session_id,
            lora_request,
        })
    }
}

impl TextLlm {
    /// Embed one text or token-ID prompt through the model's sequence pooler.
    pub async fn embed(&self, request: EmbeddingRequest) -> Result<EmbeddingOutput> {
        let request = self.processor.prepare_embedding(request)?;
        self.embed_prepared(request).await
    }

    /// Embed one request already prepared by
    /// [`TextRequestProcessor::prepare_embedding`].
    pub async fn embed_prepared(&self, request: EncodeRequest) -> Result<EmbeddingOutput> {
        EmbeddingOutput::from_encode(self.llm.encode(request).await?)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use expect_test::expect;
    use vllm_llm::PoolingOutput;
    use vllm_tokenizer::DynTokenizer;
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::*;
    use crate::TextBackend;

    struct FakeEmbeddingBackend {
        tokenizer: DynTokenizer,
    }

    impl TextBackend for FakeEmbeddingBackend {
        fn tokenizer(&self) -> DynTokenizer {
            self.tokenizer.clone()
        }

        fn model_id(&self) -> &str {
            "test-embedding-model"
        }

        fn model_vocab_size(&self) -> usize {
            512
        }

        fn tokenizer_vocab_size(&self) -> usize {
            512
        }
    }

    fn processor() -> TextRequestProcessor {
        let tokenizer = TestTokenizer::new().with_bos_token("<s>", 300).with_vocab_size(512);
        TextRequestProcessor::new(
            Arc::new(FakeEmbeddingBackend {
                tokenizer: Arc::new(tokenizer),
            }),
            4,
        )
    }

    fn request(prompt: Prompt) -> EmbeddingRequest {
        EmbeddingRequest {
            prompt,
            arrival_time: Some(42.5),
            ..EmbeddingRequest::for_test()
        }
    }

    #[test]
    fn preparation_tokenizes_and_forwards_unset_pooling_params() {
        let prepared =
            processor().prepare_embedding(request(Prompt::Text("abc".to_string()))).unwrap();

        expect![[r#"
            EncodeRequest {
                request_id: "test-embedding",
                prompt_token_ids: [
                    300,
                    97,
                    98,
                    99,
                ],
                task: Embed,
                pooling_params: PoolingParams {
                    use_activation: None,
                    dimensions: None,
                    step_tag_id: None,
                    returned_token_ids: None,
                },
                arrival_time: Some(
                    42.5,
                ),
                cache_salt: None,
                trace_headers: None,
                priority: 0,
                data_parallel_rank: None,
                session_id: None,
                lora_request: None,
            }
        "#]]
        .assert_debug_eq(&prepared);
    }

    #[test]
    fn preparation_forwards_explicit_pooling_params() {
        let mut embedding_request = request(Prompt::TokenIds(vec![1, 2]));
        embedding_request.params = EmbeddingParams {
            dimensions: Some(4),
            use_activation: Some(true),
        };

        let prepared = processor().prepare_embedding(embedding_request).unwrap();

        assert_eq!(prepared.pooling_params.use_activation, Some(true));
        assert_eq!(prepared.pooling_params.dimensions, Some(4));
    }

    #[test]
    fn preparation_applies_typed_truncation() {
        let processor = processor();
        let mut right = request(Prompt::TokenIds(vec![1, 2, 3, 4, 5]));
        right.prompt_truncation = Some(PromptTruncation {
            limit: crate::PromptTruncationLimit::Fixed(3),
            side: crate::TruncationSide::Right,
        });
        let mut left = right.clone();
        left.prompt_truncation.as_mut().unwrap().side = crate::TruncationSide::Left;

        let right_ids = processor.prepare_embedding(right).unwrap().prompt_token_ids;
        let left_ids = processor.prepare_embedding(left).unwrap().prompt_token_ids;

        expect![[r#"
            (
                [
                    1,
                    2,
                    3,
                ],
                [
                    3,
                    4,
                    5,
                ],
            )
        "#]]
        .assert_debug_eq(&(right_ids, left_ids));
    }

    /// Pooling the last token of a truncated prompt must still pool the
    /// tokenizer's own EOS, so truncation drops text and never added tokens.
    #[test]
    fn preparation_truncation_keeps_the_special_tokens_added_to_text() {
        let processor = processor();
        let truncate = |limit, side| {
            let mut embedding_request = request(Prompt::Text("abcd".to_string()));
            embedding_request.prompt_truncation = Some(PromptTruncation { limit, side });
            processor.prepare_embedding(embedding_request).unwrap().prompt_token_ids
        };

        let fixed = crate::PromptTruncationLimit::Fixed(3);
        assert_eq!(
            truncate(fixed, crate::TruncationSide::Right),
            vec![300, 97, 98]
        );
        assert_eq!(
            truncate(fixed, crate::TruncationSide::Left),
            vec![300, 99, 100]
        );
        let input_budget = crate::PromptTruncationLimit::InputBudget;
        assert_eq!(
            truncate(input_budget, crate::TruncationSide::Right),
            vec![300, 97, 98, 99]
        );
    }

    #[test]
    fn preparation_rejects_unsafe_cache_salt() {
        let mut embedding_request = request(Prompt::TokenIds(vec![1, 2]));
        embedding_request.cache_salt = Some("tenant/a".to_string());

        let error = processor().prepare_embedding(embedding_request).unwrap_err();

        assert!(matches!(error, Error::InvalidCacheSalt));
    }

    #[test]
    fn preparation_rejects_out_of_vocabulary_prompt_ids() {
        let error = processor()
            .prepare_embedding(request(Prompt::TokenIds(vec![1, 512])))
            .unwrap_err();

        assert!(matches!(
            error,
            Error::TokenIds(crate::TokenIdsError::OutOfVocab {
                parameter: "prompt",
                token_ids,
                vocab_size: 512,
            }) if token_ids == vec![512]
        ));
    }

    #[test]
    fn preparation_enforces_embedding_length_limits() {
        let processor = processor();
        let too_long = processor
            .prepare_embedding(request(Prompt::TokenIds(vec![1, 2, 3, 4, 5])))
            .unwrap_err();
        let mut invalid_truncation = request(Prompt::TokenIds(vec![1, 2, 3]));
        invalid_truncation.prompt_truncation = Some(PromptTruncation {
            limit: crate::PromptTruncationLimit::Fixed(5),
            side: crate::TruncationSide::Right,
        });
        let invalid_truncation = processor.prepare_embedding(invalid_truncation).unwrap_err();

        expect![[r#"
            [
                "This model's maximum context length is 4 tokens. However, your prompt contains 5 input tokens, which exceeds this limit even without any output tokens. Please reduce the length of the input prompt.",
                "truncate_prompt_tokens=5 cannot be greater than max_model_len = 4. Please request a smaller truncation size.",
            ]
        "#]]
        .assert_debug_eq(&vec![too_long.to_string(), invalid_truncation.to_string()]);
    }

    #[test]
    fn preparation_input_budget_keeps_the_full_context() {
        let mut embedding_request = request(Prompt::TokenIds(vec![1, 2, 3, 4, 5]));
        embedding_request.prompt_truncation = Some(PromptTruncation {
            limit: crate::PromptTruncationLimit::InputBudget,
            side: crate::TruncationSide::Right,
        });

        let prepared = processor().prepare_embedding(embedding_request).unwrap();

        assert_eq!(prepared.prompt_token_ids, vec![1, 2, 3, 4]);
    }

    /// `max_embed_len` replaces `max_model_len` (4 here) as the limit, but the
    /// engine still takes at most `max_model_len` tokens.
    #[test]
    fn preparation_uses_the_configured_embedding_limit() {
        let prepare = |max_embed_len, limit: Option<crate::PromptTruncationLimit>| {
            let mut embedding_request = request(Prompt::Text("abcd".to_string()));
            embedding_request.prompt_truncation = limit.map(|limit| PromptTruncation {
                limit,
                side: crate::TruncationSide::Right,
            });
            (processor().with_max_embed_len(Some(max_embed_len)))
                .prepare_embedding(embedding_request)
                .map(|prepared| prepared.prompt_token_ids)
                .map_err(|error| error.to_string())
        };
        let input_budget = Some(crate::PromptTruncationLimit::InputBudget);
        let fixed = Some(crate::PromptTruncationLimit::Fixed(4));

        expect![[r#"
            [
                Ok(
                    [
                        300,
                        97,
                        98,
                    ],
                ),
                Err(
                    "truncate_prompt_tokens=4 cannot be greater than max_model_len = 3. Please request a smaller truncation size.",
                ),
                Err(
                    "This model's maximum context length is 3 tokens. However, your prompt contains 5 input tokens, which exceeds this limit even without any output tokens. Please reduce the length of the input prompt.",
                ),
                Ok(
                    [
                        300,
                        97,
                        98,
                        99,
                    ],
                ),
                Err(
                    "This model's maximum context length is 4 tokens. However, your prompt contains 5 input tokens, which exceeds this limit even without any output tokens. Please reduce the length of the input prompt.",
                ),
            ]
        "#]]
        .assert_debug_eq(&[
            prepare(3, input_budget),
            prepare(3, fixed),
            prepare(3, None),
            prepare(8, fixed),
            prepare(8, input_budget),
        ]);
    }

    #[test]
    fn embedding_output_requires_a_rank_one_tensor() {
        let output = EmbeddingOutput::from_encode(EncodeOutput {
            request_id: "external-id".to_string(),
            prompt_token_ids: vec![1, 2],
            output: PoolingOutput {
                shape: vec![2],
                data: vec![0.25, -0.5],
            },
            cached_token_count: 1,
        })
        .unwrap();

        expect![[r#"
            EmbeddingOutput {
                request_id: "external-id",
                prompt_token_ids: [
                    1,
                    2,
                ],
                embedding: [
                    0.25,
                    -0.5,
                ],
                cached_token_count: 1,
            }
        "#]]
        .assert_debug_eq(&output);

        let error = EmbeddingOutput::from_encode(EncodeOutput {
            request_id: "external-id".to_string(),
            prompt_token_ids: vec![1, 2],
            output: PoolingOutput {
                shape: vec![1, 2],
                data: vec![0.25, -0.5],
            },
            cached_token_count: 0,
        })
        .unwrap_err();
        assert!(matches!(
            error,
            Error::Embedding(EmbeddingError::OutputRank { request_id, shape })
                if request_id == "external-id" && shape == vec![1, 2]
        ));
    }
}
