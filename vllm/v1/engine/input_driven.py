# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-parameter rules of the input-driven persistent-state stream mode.

`AsyncLLM`, `EngineCore` and the scheduler each apply them, so a client that
drives the engine core without `AsyncLLM` meets the same refusals.
"""

from typing import TYPE_CHECKING, NamedTuple

from vllm.exceptions import VLLMValidationError
from vllm.outputs import RequestError
from vllm.sampling_params import SamplingParams

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.lora.request import LoRARequest
    from vllm.pooling_params import PoolingParams


class ParameterRefusal(NamedTuple):
    """A request parameter an input-driven model refuses, and the message
    that names it."""

    parameter: str
    message: str

    def to_exception(self) -> VLLMValidationError:
        return VLLMValidationError(self.message, parameter=self.parameter)

    def to_request_error(self) -> RequestError:
        return RequestError(code="validation_error", message=self.message)


def not_supported(parameter: str) -> ParameterRefusal:
    return ParameterRefusal(parameter, f"{parameter} is not supported for this model")


_NOT_FIXED = frozenset(
    {
        # Refused for every request.
        "structured_outputs",
        "min_tokens",
        "repetition_detection",
        "trace_decode_token_ids",
        "logprobs",
        "logprob_token_ids",
        "prompt_logprobs",
        "prompt_logprob_token_ids",
        # Refused for a stream by `AsyncLLM`; core refuses the history readers
        # among them and leaves the rest to the client.
        "n",
        "output_kind",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "bad_words",
        "thinking_token_budget",
        # Ignored, or derived and internal.
        "max_tokens",
        "flat_logprobs",
        "prompt_logprob_start",
        "skip_clone",
        "output_text_buffer_length",
        "_eos_token_id",
        "_all_stop_token_ids",
        "_stop_token_ids_set",
        "_watermarking_skipped",
        "_bad_words_token_ids",
        "_detokenize_logprobs",
    }
)

FIXED_PARAMETERS: tuple[str, ...] = tuple(
    name for name in SamplingParams.__struct_fields__ if name not in _NOT_FIXED
)
"""The `SamplingParams` fields an input-driven stream takes from its admission
parameters; a field added later is fixed until it is classified."""


def refused_parameter(
    params: "SamplingParams | PoolingParams | None",
    lora_request: "LoRARequest | None" = None,
) -> ParameterRefusal | None:
    """The first parameter that no request of an input-driven model takes: a
    field the mode cannot serve, or a LoRA adapter."""
    if isinstance(params, SamplingParams):
        refused = (
            ("structured_outputs", params.structured_outputs is not None),
            ("min_tokens", params.min_tokens > 0),
            ("repetition_detection", params.repetition_detection is not None),
            ("trace_decode_token_ids", params.trace_decode_token_ids is not None),
            ("logprobs", params.logprobs is not None),
            ("logprob_token_ids", bool(params.logprob_token_ids)),
            ("prompt_logprobs", params.prompt_logprobs is not None),
            (
                "prompt_logprob_token_ids",
                params.prompt_logprob_token_ids is not None,
            ),
        )
        for parameter, is_refused in refused:
            if is_refused:
                return not_supported(parameter)
    if lora_request is not None:
        return not_supported("lora_request")
    return None


def refused_stream_parameter(
    params: "SamplingParams | PoolingParams | None",
    lora_request: "LoRARequest | None" = None,
) -> ParameterRefusal | None:
    """`refused_parameter`, and for a stream's admission or input also a field
    whose effect reads the stream's output history."""
    if (refusal := refused_parameter(params, lora_request)) is not None:
        return refusal
    if not isinstance(params, SamplingParams):
        return None
    history_readers = (
        ("presence_penalty", params.presence_penalty != 0),
        ("frequency_penalty", params.frequency_penalty != 0),
        ("repetition_penalty", params.repetition_penalty != 1),
        ("bad_words", bool(params.bad_words)),
        ("thinking_token_budget", params.thinking_token_budget is not None),
    )
    for parameter, is_refused in history_readers:
        if is_refused:
            return not_supported(parameter)
    return None


def logits_processors_refusal(model_config: "ModelConfig") -> ParameterRefusal | None:
    """The refusal of an input-driven stream's admission while the model loads
    custom logits processors, from either source `AsyncLLM` reads.

    Scans the installed entry points on each call.
    """
    from vllm.v1.worker.gpu.sample.logits_processor import loader

    if model_config.logits_processors or loader.entry_points(
        group=loader.LOGITSPROCS_GROUP
    ):
        return not_supported("logits_processors")
    return None


def changed_fixed_parameter(
    params: SamplingParams, snapshot: SamplingParams
) -> ParameterRefusal | None:
    """The first fixed field whose value in an input's processed `params`
    differs from the stream's processed admission `snapshot`.

    `stop_token_ids` compares as a set, since input processing merges the
    generation config's EOS ids into it in no fixed order.
    """
    for name in FIXED_PARAMETERS:
        value, admitted = getattr(params, name), getattr(snapshot, name)
        if name == "stop_token_ids":
            value, admitted = set(value or ()), set(admitted or ())
        if value != admitted:
            return ParameterRefusal(
                name, f"{name} must keep the value the stream was admitted with"
            )
    return None
