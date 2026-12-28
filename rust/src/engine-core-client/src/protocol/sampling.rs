// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeSet, HashMap};
use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};
use serde_default::DefaultFromSerde;

use crate::protocol::structured_outputs::EngineCoreStructuredOutputsParams;
use crate::protocol::tensor::WireNdArray;

fn default_top_p() -> f32 {
    1.0
}

fn default_repetition_penalty() -> f32 {
    1.0
}

fn default_temperature() -> f32 {
    1.0
}

fn default_watermarking() -> bool {
    true
}

fn default_max_tokens() -> u32 {
    16
}

///
/// Parameters for detecting repetitive N-gram patterns in output tokens.
///
/// Mirrors Python's `RepetitionDetectionParams`:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/sampling_params.py#L109-L144>
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RepetitionDetectionParams {
    /// Maximum N-gram size to check. 0 disables detection.
    pub max_pattern_size: u32,
    /// Minimum N-gram size to check. Defaults to 1 when zero.
    pub min_pattern_size: u32,
    /// Minimum number of repetitions to trigger detection (must be >= 2).
    pub min_count: u32,
}

impl RepetitionDetectionParams {
    /// Return `true` when the params are effectively disabled (max_pattern_size
    /// is 0).
    pub fn is_disabled(&self) -> bool {
        self.max_pattern_size == 0
    }
}

/// Per-request control of server-configured reasoning loop breaking
/// (`thinking_loop_break`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged, expecting = "expected a boolean, \"force\", or \"ramp\"")]
pub enum ThinkingLoopBreak {
    /// `true` follows the server configuration, like an absent field; `false`
    /// opts the request out.
    Enabled(bool),
    /// Picks the release in place of the server's `loop_break_release`.
    Release(ThinkingLoopBreakRelease),
}

impl ThinkingLoopBreak {
    /// Whether the request leaves loop breaking to the server configuration.
    pub fn follows_server_config(self) -> bool {
        self == Self::Enabled(true)
    }
}

/// How a loop break releases the forced end of the reasoning section.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLoopBreakRelease {
    Force,
    Ramp,
}

/// Engine-core-facing sampling parameters for text generation.
///
/// This is the normalized southbound subset used by the Rust frontend when it
/// talks to Python engine-core over the wire. User-facing request semantics
/// such as `stop` strings, `n`, `ignore_eos`, and output aggregation mode are
/// intentionally handled by higher layers before values reach this DTO.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/sampling_params.py#L155-L291>
// Python's SamplingParams is `omit_defaults=True`, so msgpack drops
// default-valued keys; default the whole struct. Per-field fns cover the
// non-zero defaults.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, DefaultFromSerde)]
#[serde(default)]
pub struct EngineCoreSamplingParams {
    /// Controls randomness. Lower values are more deterministic; zero means
    /// greedy sampling.
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    /// Whether to apply the engine's configured watermark to this request.
    #[serde(default = "default_watermarking")]
    pub watermarking: bool,
    /// Cumulative probability threshold for nucleus sampling.
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    /// Maximum number of top tokens to consider. `0` means all tokens.
    pub top_k: u32,
    /// Random seed used by the sampler when present.
    pub seed: Option<i64>,
    /// Maximum number of tokens to generate per output sequence.
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    /// Minimum number of tokens to generate before EOS or stop-token handling.
    pub min_tokens: u32,
    /// Maximum number of reasoning ("thinking") tokens to emit before the
    /// reasoning section is force-closed. `None` means unlimited; the
    /// user-facing `-1` sentinel is normalized to `None` by the frontend before
    /// reaching this DTO, so only non-negative values are sent. Enforced
    /// engine-side (and only when a reasoning parser is configured).
    pub thinking_token_budget: Option<u64>,
    /// Per-request control of server-configured reasoning loop breaking. `None`
    /// follows the server configuration. Applied engine-side.
    pub thinking_loop_break: Option<ThinkingLoopBreak>,
    /// Number of log probabilities to return per generated token.
    ///
    /// `None` disables sample logprobs. `-1` requests the full vocabulary.
    pub logprobs: Option<i32>,
    /// Number of log probabilities to return per prompt token.
    ///
    /// `None` disables prompt logprobs. `-1` requests the full vocabulary.
    pub prompt_logprobs: Option<i32>,
    /// `[num_rows, num_ids]` candidate token IDs per scored causal prompt row,
    /// `-1` padding shorter rows.
    pub prompt_logprob_token_ids: Option<WireNdArray>,
    /// First causal prompt row to score; `None` scores from the first row.
    pub prompt_logprob_start: Option<u32>,
    /// Minimum probability threshold for token sampling.
    pub min_p: f32,
    /// Frequency penalty applied by the sampler.
    pub frequency_penalty: f32,
    /// Presence penalty applied by the sampler.
    pub presence_penalty: f32,
    /// Repetition penalty applied by the sampler.
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f32,
    /// Parameters for detecting repetitive N-gram patterns. `None` disables
    /// detection.
    pub repetition_detection: Option<RepetitionDetectionParams>,
    /// Token IDs that stop generation.
    pub stop_token_ids: Vec<u32>,
    /// Primary EOS token ID used by engine-core's dedicated EOS stop path.
    ///
    /// This mirrors Python's internal `_eos_token_id` field and is derived by
    /// the frontend from tokenizer/model metadata rather than supplied directly
    /// by end users.
    #[serde(rename = "_eos_token_id")]
    pub eos_token_id: Option<u32>,
    /// Complete stop-token set used by engine-core for `min_tokens` masking.
    ///
    /// This mirrors Python's internal `_all_stop_token_ids` field and should
    /// contain explicit `stop_token_ids` plus any frontend-derived EOS token
    /// IDs.
    #[serde(rename = "_all_stop_token_ids")]
    pub all_stop_token_ids: BTreeSet<u32>,
    /// Logit biases to apply during sampling.
    /// Keys are token IDs
    pub logit_bias: Option<HashMap<u32, f32>>,
    /// Restrict output to these token IDs only.
    pub allowed_token_ids: Option<Vec<u32>>,
    /// Tokenized bad words to avoid during generation.
    #[serde(rename = "_bad_words_token_ids")]
    pub bad_words_token_ids: Option<Vec<Vec<u32>>>,
    /// Parameters for configuring structured outputs (guided decoding).
    pub structured_outputs: Option<EngineCoreStructuredOutputsParams>,
    /// Specific token IDs for which log probabilities should be returned at
    /// each position.
    ///
    /// When set, the engine returns logprobs for exactly these tokens in
    /// addition to the sampled/scored token. Mutually exclusive with the
    /// `logprobs` count field in practice.
    pub logprob_token_ids: Option<Vec<u32>>,
    /// If `Some(true)`, the request will not attempt to read from the prefix
    /// cache; newly computed blocks may still populate the cache. `None`
    /// defers to engine-core defaults.
    pub skip_reading_prefix_cache: Option<bool>,
    /// Additional request parameters for custom extensions (from `vllm_xargs`).
    pub extra_args: Option<HashMap<String, serde_json::Value>>,
    /// Number of prompt tokens to skip from returned routed-expert data.
    /// A value of zero returns routing data for the entire prompt.
    pub routed_experts_prompt_start: u32,
    /// Number of newly generated tokens to batch into each streamed output.
    /// The first and final outputs are always emitted immediately. Engine-core
    /// ignores it; [`EngineCoreClient::call`](crate::EngineCoreClient::call)
    /// batches output deliveries by it.
    pub stream_interval: Option<NonZeroU32>,
}

impl EngineCoreSamplingParams {
    /// Entries per sample logprobs row this request asks for: the sampled token
    /// plus Python's `SamplingParams.num_logprobs` candidates (`logprobs`, else
    /// one per `logprob_token_ids` entry). `None` keeps the whole row: `-1`
    /// asks for the full vocabulary, and a request without sample logprobs gets
    /// no rows.
    pub(crate) fn sample_logprobs_width(&self) -> Option<usize> {
        let num_logprobs = match (self.logprobs, &self.logprob_token_ids) {
            (Some(num_logprobs), _) => usize::try_from(num_logprobs).ok()?,
            (None, Some(token_ids)) if !token_ids.is_empty() => token_ids.len(),
            (None, _) => return None,
        };
        Some(num_logprobs + 1)
    }

    /// Constructs a default sampling params for testing purposes only.
    pub fn for_test() -> Self {
        Self {
            temperature: 1.0,
            watermarking: true,
            top_p: 1.0,
            top_k: 0,
            seed: None,
            max_tokens: 65536,
            min_tokens: 0,
            thinking_token_budget: None,
            thinking_loop_break: None,
            logprobs: None,
            prompt_logprobs: None,
            prompt_logprob_token_ids: None,
            prompt_logprob_start: None,
            min_p: 0.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            repetition_detection: None,
            stop_token_ids: Vec::new(),
            eos_token_id: None,
            all_stop_token_ids: BTreeSet::new(),
            logit_bias: None,
            allowed_token_ids: None,
            bad_words_token_ids: None,
            structured_outputs: None,
            logprob_token_ids: None,
            skip_reading_prefix_cache: None,
            extra_args: None,
            routed_experts_prompt_start: 0,
            stream_interval: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use rmpv::Value;

    use super::{EngineCoreSamplingParams, RepetitionDetectionParams};
    use crate::protocol::request::EngineCoreRequest;
    use crate::protocol::{decode_msgpack, encode_msgpack};

    /// Like Python, omitted fields default to 0, and `null` is still rejected.
    #[test]
    fn repetition_detection_params_default_omitted_fields() {
        let parse = |json| serde_json::from_str::<RepetitionDetectionParams>(json);
        let params = |max_pattern_size, min_count| RepetitionDetectionParams {
            max_pattern_size,
            min_pattern_size: 0,
            min_count,
        };

        assert_eq!(parse("{}").unwrap(), params(0, 0));
        assert_eq!(parse(r#"{"max_pattern_size": 4}"#).unwrap(), params(4, 0));
        assert_eq!(parse(r#"{"min_count": 3}"#).unwrap(), params(0, 3));
        parse(r#"{"max_pattern_size": null}"#).unwrap_err();
        parse(r#"{"min_count": "3"}"#).unwrap_err();
    }

    /// Python types the field `bool | Literal["force", "ramp"] | None`.
    #[test]
    fn thinking_loop_break_is_a_scalar_on_the_wire() {
        let parse = |value: &serde_json::Value| {
            serde_json::from_value::<EngineCoreSamplingParams>(
                serde_json::json!({"thinking_loop_break": value}),
            )
        };

        for value in [
            serde_json::json!(true),
            serde_json::json!(false),
            serde_json::json!("force"),
            serde_json::json!("ramp"),
        ] {
            let params = parse(&value).unwrap();
            let bytes = encode_msgpack(&params).unwrap();
            let wire: serde_json::Value = decode_msgpack(&bytes).unwrap();
            assert_eq!(wire["thinking_loop_break"], value);
            assert_eq!(
                decode_msgpack::<EngineCoreSamplingParams>(&bytes).unwrap(),
                params
            );
        }
        assert_eq!(
            parse(&serde_json::Value::Null).unwrap().thinking_loop_break,
            None
        );
        for value in [serde_json::json!("Force"), serde_json::json!(1)] {
            assert!(parse(&value).is_err(), "{value}");
        }
    }

    /// A real `sampling_params` is a sparse `omit_defaults` map; absent fields
    /// must fall back to defaults. `python_compat` can't catch this since Rust
    /// encodes full maps (see `engine_core_request_serializes_as_full_array`).
    #[test]
    fn decodes_sampling_params_with_omitted_defaults() {
        let sampling_params = Value::Map(vec![
            (
                Value::from("stop_token_ids"),
                Value::Array(vec![Value::from(151643u32)]),
            ),
            (Value::from("skip_reading_prefix_cache"), Value::from(false)),
        ]);
        let request = Value::Array(vec![
            Value::from("req-omit-defaults"),
            // Prompt token ids as a uint32 ndarray tuple with raw-view data.
            Value::Array(vec![
                Value::from("=u4"),
                Value::Array(vec![Value::from(3)]),
                Value::Ext(3, bytemuck::cast_slice::<u32, u8>(&[1, 2, 3]).to_vec()),
            ]),
            Value::Nil,
            sampling_params,
            Value::Nil,
            Value::from(1.0f64),
        ]);

        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &request).unwrap();

        let decoded: EngineCoreRequest = decode_msgpack(&bytes)
            .expect("a real omit_defaults request must decode (regression: missing field)");

        assert_eq!(decoded.request_id, "req-omit-defaults");
        let sampling = decoded.sampling_params.expect("sampling params present");

        assert_eq!(sampling.stop_token_ids, vec![151643]);
        assert_eq!(sampling.skip_reading_prefix_cache, Some(false));

        // Omitted fields -> Python defaults.
        assert_eq!(sampling.temperature, 1.0);
        assert!(sampling.watermarking);
        assert_eq!(sampling.top_p, 1.0);
        assert_eq!(sampling.top_k, 0);
        assert_eq!(sampling.seed, None);
        assert_eq!(sampling.max_tokens, 16);
        assert_eq!(sampling.min_tokens, 0);
        assert_eq!(sampling.min_p, 0.0);
        assert_eq!(sampling.frequency_penalty, 0.0);
        assert_eq!(sampling.presence_penalty, 0.0);
        assert_eq!(sampling.repetition_penalty, 1.0);
        assert_eq!(sampling.repetition_detection, None);
        assert_eq!(sampling.logprobs, None);
        assert_eq!(sampling.prompt_logprobs, None);
        assert_eq!(sampling.eos_token_id, None);
        assert!(sampling.all_stop_token_ids.is_empty());
    }
}
