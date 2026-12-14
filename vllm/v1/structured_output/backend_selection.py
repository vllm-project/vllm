# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select and validate the backend that compiles a structured-output request."""

import json
from typing import TYPE_CHECKING, Literal

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams
from vllm.utils.mistral import is_mistral_tokenizer
from vllm.v1.structured_output.backend_types import StructuredOutputBackend
from vllm.v1.structured_output.utils import grammar_is_likely_lark

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.structured_outputs import StructuredOutputsBackend
    from vllm.tokenizers import TokenizerLike


BackendName = Literal["xgrammar", "guidance", "outlines"]


def _is_non_tekken_mistral(tokenizer: "TokenizerLike") -> bool:
    return is_mistral_tokenizer(tokenizer) and not tokenizer.is_tekken


def _get_llg_tokenizer(tokenizer: "TokenizerLike"):
    return tokenizer.llg_tokenizer if is_mistral_tokenizer(tokenizer) else None


def resolve_structured_output_backend(
    sampling_params: SamplingParams,
    backend: "StructuredOutputsBackend",
    tokenizer: "TokenizerLike",
) -> BackendName:
    """Resolve and return the backend that compiles `sampling_params`."""
    from vllm.v1.structured_output import backend_guidance
    from vllm.v1.structured_output.backend_outlines import (
        validate_structured_output_request_outlines,
    )
    from vllm.v1.structured_output.backend_xgrammar import (
        validate_xgrammar_grammar,
    )

    structured_outputs = sampling_params.structured_outputs
    assert structured_outputs is not None

    if backend.startswith("xgrammar"):
        validate_xgrammar_grammar(sampling_params)
        return "xgrammar"

    if backend.startswith("guidance"):
        if not backend_guidance.GuidanceBackend.is_tokenizer_supported(tokenizer):
            raise VLLMValidationError(
                "The 'guidance' structured output backend does not support this "
                "tokenizer. Use the 'xgrammar' or 'outlines' backend, or "
                "configure a fast tokenizer instead."
            )
        backend_guidance.validate_guidance_grammar(
            sampling_params,
            tokenizer=_get_llg_tokenizer(tokenizer),
        )
        return "guidance"

    if backend == "outlines":
        validate_structured_output_request_outlines(sampling_params)
        return "outlines"

    if backend != "auto":
        raise VLLMValidationError(f"Unsupported structured output backend: {backend}")

    if (
        is_mistral_tokenizer(tokenizer)
        and tokenizer.is_tekken
        and structured_outputs.grammar
        and grammar_is_likely_lark(structured_outputs.grammar)
    ):
        # Lark grammars for Tekken Mistral tokenizers, including the ones the
        # Mistral tool parser generates, go to guidance. llguidance takes the
        # tokenizer from mistral-common and never lets a regex match a special
        # token. The xgrammar backend declares no special tokens for Mistral
        # tokenizers, so a regex like `.` can match `[TOOL_CALLS]` or `[INST]`
        # as plain text.
        backend_guidance.validate_guidance_grammar(
            sampling_params, tokenizer=_get_llg_tokenizer(tokenizer)
        )
        return "guidance"

    try:
        validate_xgrammar_grammar(sampling_params)
        return "xgrammar"
    except VLLMValidationError:
        # The request either failed validation or includes JSON schema
        # feature(s) that are not supported in xgrammar.
        skip_guidance = _is_non_tekken_mistral(tokenizer)

        if not skip_guidance and structured_outputs.json:
            if isinstance(structured_outputs.json, str):
                try:
                    schema = json.loads(structured_outputs.json)
                except json.JSONDecodeError as e:
                    raise VLLMValidationError(
                        "Invalid JSON grammar specification."
                    ) from e
            else:
                schema = structured_outputs.json
            skip_guidance = backend_guidance.has_guidance_unsupported_json_features(
                schema
            )

        if skip_guidance:
            # Fall back to outlines for non-Tekken Mistral tokenizers or
            # schemas containing features unsupported by guidance.
            validate_structured_output_request_outlines(sampling_params)
            return "outlines"

        if not backend_guidance.GuidanceBackend.is_tokenizer_supported(tokenizer):
            raise VLLMValidationError(
                "No compatible structured output backend was found for "
                "this request. XGrammar rejected the constraint, and "
                "Guidance does not support this tokenizer. Configure a "
                "fast tokenizer or select a compatible backend explicitly."
            ) from None
        backend_guidance.validate_guidance_grammar(
            sampling_params,
            tokenizer=_get_llg_tokenizer(tokenizer),
        )
        return "guidance"


def create_structured_output_backend(
    backend_name: BackendName,
    vllm_config: "VllmConfig",
    tokenizer: "TokenizerLike",
    vocab_size: int,
) -> StructuredOutputBackend:
    """Instantiate the named structured-output backend."""
    if backend_name == "xgrammar":
        from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

        return XgrammarBackend(
            vllm_config,
            tokenizer=tokenizer,
            vocab_size=vocab_size,
        )
    if backend_name == "guidance":
        from vllm.v1.structured_output.backend_guidance import GuidanceBackend

        return GuidanceBackend(
            vllm_config,
            tokenizer=tokenizer,
            vocab_size=vocab_size,
        )
    if backend_name == "outlines":
        from vllm.v1.structured_output.backend_outlines import OutlinesBackend

        return OutlinesBackend(
            vllm_config,
            tokenizer=tokenizer,
            vocab_size=vocab_size,
        )
    raise ValueError(f"Unsupported structured output backend: {backend_name}")
