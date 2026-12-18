# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select and compile the backend for a structured-output request."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, NamedTuple

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams
from vllm.utils.mistral import is_mistral_tokenizer
from vllm.v1.structured_output.backend_types import (
    StructuredOutputBackend,
    StructuredOutputGrammar,
    StructuredOutputKey,
)
from vllm.v1.structured_output.request import get_structured_output_key
from vllm.v1.structured_output.utils import grammar_is_likely_lark

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.structured_outputs import StructuredOutputsBackend
    from vllm.tokenizers import TokenizerLike


BackendName = Literal["xgrammar", "guidance", "outlines"]
BackendFactory = Callable[[BackendName], StructuredOutputBackend]


class CompiledStructuredOutput(NamedTuple):
    backend_name: BackendName
    backend: StructuredOutputBackend
    grammar: StructuredOutputGrammar
    key: StructuredOutputKey


def _guidance_tokenizer_supported(tokenizer: "TokenizerLike") -> bool:
    from vllm.v1.structured_output.backend_guidance import GuidanceBackend

    return GuidanceBackend.is_tokenizer_supported(tokenizer)


def _raise_guidance_tokenizer_error() -> None:
    raise VLLMValidationError(
        "The 'guidance' structured output backend does not support this "
        "tokenizer. Use the 'xgrammar' or 'outlines' backend, or configure a "
        "fast tokenizer instead."
    )


def compile_structured_output(
    sampling_params: SamplingParams,
    backend: "StructuredOutputsBackend",
    tokenizer: "TokenizerLike",
    backend_factory: BackendFactory,
) -> CompiledStructuredOutput:
    """Compile `sampling_params`, returning the backend that succeeded.

    An explicitly selected backend is tried alone and its failure is raised. With
    "auto", xgrammar and guidance are tried in order and the first one that
    compiles wins; Lark grammars on Tekken Mistral tokenizers go straight to
    guidance. Guidance supports Tekken Mistral but not other Mistral tokenizers,
    so outlines is the fallback for the latter.
    """
    structured_outputs = sampling_params.structured_outputs
    assert structured_outputs is not None

    is_auto = backend == "auto"
    is_mistral = is_mistral_tokenizer(tokenizer)
    backend_names: tuple[BackendName, ...]
    if is_auto:
        if (
            is_mistral
            and tokenizer.is_tekken
            and structured_outputs.grammar
            and grammar_is_likely_lark(structured_outputs.grammar)
        ):
            # Tekken Mistral tool parsers generate Lark grammars for llguidance,
            # which never lets a regex consume special tokens; xgrammar can match
            # e.g. `[TOOL_CALLS]` as plain text, so guidance is the only candidate.
            backend_names = ("guidance",)
        elif is_mistral and not tokenizer.is_tekken:
            backend_names = ("xgrammar", "outlines")
        else:
            backend_names = ("xgrammar", "guidance")
    elif backend == "xgrammar":
        backend_names = ("xgrammar",)
    elif backend == "guidance":
        backend_names = ("guidance",)
    elif backend == "outlines":
        backend_names = ("outlines",)
    else:
        raise VLLMValidationError(f"Unsupported structured output backend: {backend}")

    try:
        key = get_structured_output_key(structured_outputs)
    except (TypeError, ValueError) as e:
        raise VLLMValidationError(str(e)) from e
    request_type, grammar_spec = key

    errors: list[str] = []
    for backend_name in backend_names:
        if backend_name == "guidance" and not _guidance_tokenizer_supported(tokenizer):
            if is_auto:
                errors.append("guidance: unsupported tokenizer")
                continue
            _raise_guidance_tokenizer_error()

        try:
            backend_instance = backend_factory(backend_name)
            grammar = backend_instance.compile_grammar(
                request_type,
                grammar_spec,
                stop_token_ids=sampling_params.all_stop_token_ids,
            )
            return CompiledStructuredOutput(
                backend_name, backend_instance, grammar, key
            )
        except Exception as e:
            if is_auto:
                errors.append(f"{backend_name}: {e}")
                continue
            if isinstance(e, VLLMValidationError):
                raise
            raise VLLMValidationError(
                f"Failed to compile the structured output constraint with "
                f"the '{backend_name}' backend: {e}"
            ) from e

    raise VLLMValidationError(
        "No structured output backend could compile this request: " + "; ".join(errors)
    )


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
