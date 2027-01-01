// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use thiserror::Error;
use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;

use crate::request::SamplingParams;

#[derive(Debug, Error, PartialEq)]
pub enum SamplingParamsError {
    #[error("{parameter} must be a finite number, got {value}")]
    NotFinite { parameter: &'static str, value: f32 },
    #[error("{parameter} must be in {expected}, got {value}")]
    OutOfRange {
        parameter: &'static str,
        value: f32,
        expected: &'static str,
    },
    #[error("max_tokens must be at least 1, got 0")]
    InvalidMaxTokens,
    #[error("trace_decode_token_ids must be a non-empty list.")]
    EmptyTrace,
    #[error("trace_decode_token_ids requires n=1.")]
    TraceRequiresSingleSample,
    #[error("trace_decode_token_ids is not supported with {parameter}.")]
    IncompatibleWithTrace { parameter: &'static str },
    #[error(
        "routed_experts_prompt_start must be between 0 and the prompt length \
         ({prompt_len}), inclusive, got {value}"
    )]
    RoutedExpertsPromptStartOutOfRange { value: u32, prompt_len: u32 },
}

impl SamplingParamsError {
    /// The canonical request parameter name for this validation error.
    pub fn param(&self) -> &'static str {
        match self {
            Self::NotFinite { parameter, .. } | Self::OutOfRange { parameter, .. } => parameter,
            Self::EmptyTrace
            | Self::TraceRequiresSingleSample
            | Self::IncompatibleWithTrace { .. } => "trace_decode_token_ids",
            Self::InvalidMaxTokens => "max_tokens",
            Self::RoutedExpertsPromptStartOutOfRange { .. } => "routed_experts_prompt_start",
        }
    }
}

pub(super) fn validate_trace_replay(params: &SamplingParams) -> Result<(), SamplingParamsError> {
    let Some(trace) = &params.trace_decode_token_ids else {
        return Ok(());
    };
    if trace.is_empty() {
        return Err(SamplingParamsError::EmptyTrace);
    }
    for (parameter, present) in [
        ("prompt_logprobs", params.prompt_logprobs.is_some()),
        (
            "prompt_logprob_token_ids",
            params.prompt_logprob_token_ids.is_some(),
        ),
        ("structured_outputs", params.structured_outputs.is_some()),
        (
            "repetition_detection",
            params.repetition_detection.is_some(),
        ),
        (
            "thinking_token_budget",
            params.thinking_token_budget.is_some_and(|n| n != -1),
        ),
        (
            "bad_words",
            params.bad_words.as_ref().is_some_and(|words| !words.is_empty()),
        ),
        (
            "bad_words_token_ids",
            params.bad_words_token_ids.as_ref().is_some_and(|ids| !ids.is_empty()),
        ),
    ] {
        if present {
            return Err(SamplingParamsError::IncompatibleWithTrace { parameter });
        }
    }
    Ok(())
}

fn validate_frequency_penalty(value: f32) -> Result<(), SamplingParamsError> {
    validate_closed_range("frequency_penalty", value, -2.0, 2.0, "[-2, 2]")
}

fn validate_presence_penalty(value: f32) -> Result<(), SamplingParamsError> {
    validate_closed_range("presence_penalty", value, -2.0, 2.0, "[-2, 2]")
}

fn validate_temperature(value: f32) -> Result<(), SamplingParamsError> {
    validate_finite("temperature", value)?;
    validate_closed_range("temperature", value, 0.0, 2.0, "[0, 2]")
}

fn validate_top_p(value: f32) -> Result<(), SamplingParamsError> {
    if value > 0.0 && value <= 1.0 {
        return Ok(());
    }
    Err(SamplingParamsError::OutOfRange {
        parameter: "top_p",
        value,
        expected: "(0, 1]",
    })
}

fn validate_min_p(value: f32) -> Result<(), SamplingParamsError> {
    validate_closed_range("min_p", value, 0.0, 1.0, "[0, 1]")
}

fn validate_repetition_penalty(value: f32) -> Result<(), SamplingParamsError> {
    validate_finite("repetition_penalty", value)?;
    if value > 0.0 {
        return Ok(());
    }
    Err(SamplingParamsError::OutOfRange {
        parameter: "repetition_penalty",
        value,
        expected: "(0, inf)",
    })
}

/// Validate explicit sampling-parameter values that do not depend on model
/// defaults or prompt length.
pub(crate) fn validate_explicit_sampling_params(
    params: &SamplingParams,
) -> Result<(), SamplingParamsError> {
    if let Some(temperature) = params.temperature {
        validate_temperature(temperature)?;
    }
    if let Some(top_p) = params.top_p {
        validate_top_p(top_p)?;
    }
    if let Some(min_p) = params.min_p {
        validate_min_p(min_p)?;
    }
    if let Some(frequency_penalty) = params.frequency_penalty {
        validate_frequency_penalty(frequency_penalty)?;
    }
    if let Some(presence_penalty) = params.presence_penalty {
        validate_presence_penalty(presence_penalty)?;
    }
    if let Some(repetition_penalty) = params.repetition_penalty {
        validate_repetition_penalty(repetition_penalty)?;
    }
    if params.max_tokens == Some(0) {
        return Err(SamplingParamsError::InvalidMaxTokens);
    }
    Ok(())
}

pub(crate) fn validate_resolved_sampling_params(
    params: &EngineCoreSamplingParams,
) -> Result<(), SamplingParamsError> {
    validate_temperature(params.temperature)?;
    validate_top_p(params.top_p)?;
    validate_min_p(params.min_p)?;
    validate_frequency_penalty(params.frequency_penalty)?;
    validate_presence_penalty(params.presence_penalty)?;
    validate_repetition_penalty(params.repetition_penalty)
}

fn validate_finite(parameter: &'static str, value: f32) -> Result<(), SamplingParamsError> {
    if value.is_finite() {
        return Ok(());
    }
    Err(SamplingParamsError::NotFinite { parameter, value })
}

fn validate_closed_range(
    parameter: &'static str,
    value: f32,
    min: f32,
    max: f32,
    expected: &'static str,
) -> Result<(), SamplingParamsError> {
    if value >= min && value <= max {
        return Ok(());
    }
    Err(SamplingParamsError::OutOfRange {
        parameter,
        value,
        expected,
    })
}
