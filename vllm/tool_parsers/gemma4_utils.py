# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 Google Inc. HuggingFace Inc. team. All rights reserved.

"""Gemma4 tool call parsing utilities for offline inference.

Standalone functions that parse decoded model text to extract tool calls
from Gemma4 models. These are pure-Python utilities with zero heavy
dependencies — they work on raw decoded strings from any inference
backend (vLLM, HuggingFace, TGI, etc.).

For the OpenAI-compatible API server tool parser (streaming +
non-streaming), see `vllm.tool_parsers.gemma4_tool_parser`.
For thinking/reasoning output parsing, see
`vllm.reasoning.gemma4_utils`.

Usage with vLLM offline inference::

    from vllm import LLM, SamplingParams
    from vllm.tool_parsers.gemma4_utils import (
        parse_tool_calls,
        has_tool_response_tag,
    )

    llm = LLM(model="google/gemma-4-it")
    outputs = llm.generate(prompt, SamplingParams(...))
    text = tokenizer.decode(outputs[0].outputs[0].token_ids, skip_special_tokens=False)

    # Extract tool calls
    tool_calls = parse_tool_calls(text)
    for tc in tool_calls:
        print(f"{tc['name']}({tc['arguments']})")

Ported from `transformers.models.gemma4.utils_gemma4` so that vLLM users
do not need a transformers dependency for output parsing.
"""

import regex as re

_TOOL_RESPONSE_START_TAG = "<|tool_response>"
_STRING_DELIM = '<|"|>'
_STRING_DELIM_LEN = len(_STRING_DELIM)


def _unquoted_spans(text: str) -> list[tuple[int, int]]:
    """Return ``(start, end)`` slices of *text* outside ``<|"|>...<|"|>`` strings."""
    spans: list[tuple[int, int]] = []
    pos = 0
    n = len(text)
    while pos <= n:
        open_idx = text.find(_STRING_DELIM, pos)
        if open_idx == -1:
            spans.append((pos, n))
            break
        spans.append((pos, open_idx))
        close_idx = text.find(_STRING_DELIM, open_idx + _STRING_DELIM_LEN)
        if close_idx == -1:
            break
        pos = close_idx + _STRING_DELIM_LEN
    return spans


def _extract_braced_args(text: str, open_brace_idx: int) -> tuple[str, int] | None:
    """Extract the balanced ``{...}`` argument body starting at *open_brace_idx*.

    Respects Gemma4's ``<|"|>`` string delimiters so braces inside string
    literals and nested object arguments do not prematurely terminate the match.

    Returns:
        ``(inner_args, end_idx)`` where *end_idx* is the index just past the
        matching ``}``, or ``None`` if the opening brace is never closed.

    """
    depth = 1
    in_string = False
    i = open_brace_idx + 1
    n = len(text)

    while i < n:
        if text.startswith(_STRING_DELIM, i):
            in_string = not in_string
            i += _STRING_DELIM_LEN
            continue
        if not in_string:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[open_brace_idx + 1 : i], i + 1
        i += 1
    return None


def _parse_tool_arguments(args_str: str) -> dict[str, str]:
    """Parse tool call arguments from the Gemma4 compact format.

    Delegates to the native `<|"|>`-aware parser from
    `vllm.parser.gemma4`, which handles internal quotes, nested
    objects, arrays, and all Gemma4 value types correctly.

    Args:
        args_str: Raw argument string from inside `call:name{...}`.

    Returns:
        Dictionary of argument name → string value.

    """
    if not args_str or not args_str.strip():
        return {}

    from vllm.parser.gemma4 import _parse_gemma4_args

    parsed = _parse_gemma4_args(args_str)
    return {k: str(v) if not isinstance(v, str) else v for k, v in parsed.items()}


def parse_tool_calls(text: str, *, strict: bool = False) -> list[dict]:
    """Parse tool calls from decoded Gemma4 model output.

    Uses a tiered parsing strategy to handle known output variations in
    Gemma4 models, which may emit
    non-standard tool call formats.

    Parsing tiers:
        1. **Standard**: `<|tool_call>call:name{args}<tool_call|>`
           (special token IDs 48/49 in decoded text)
        2. **Fallback** (when `strict=False`): bare `call:name{args}`
           patterns, including `<call>name{args}` (fragmented tokens from
           multimodal inputs)

    Args:
        text: Decoded model output text (from `tokenizer.decode(...,
            skip_special_tokens=False)`).
        strict: If `True`, only match the standard `<|tool_call>` format.
            If `False` (default), also try fallback patterns for
            known Gemma4 output variations.

    Returns:
        A list of dicts, each with keys:
            - `"name"`: The tool function name (e.g. `"get_weather"`).
            - `"arguments"`: A dict of argument name → value.

    Example::

        >>> from vllm.tool_parsers.gemma4_utils import parse_tool_calls
        >>> output = tokenizer.decode(outputs[0], skip_special_tokens=False)
        >>> tool_calls = parse_tool_calls(output)
        >>> for tc in tool_calls:
        ...     print(f"Call: {tc['name']}({tc['arguments']})")

    """
    results = []

    # Tier 1: Standard format with special tokens.
    # <|tool_call>call:name{args}<tool_call|>
    # Note: Some Gemma4 models emit <turn|> instead of <tool_call|>.
    standard_pattern = r"<\|tool_call\>call:(\w+)\{(.*?)\}(?:<tool_call\|>|<turn\|>)"
    for match in re.finditer(standard_pattern, text, re.DOTALL):
        name, args_str = match.group(1), match.group(2)
        results.append(
            {
                "name": name,
                "arguments": _parse_tool_arguments(args_str),
            }
        )

    if results or strict:
        return results

    # Tier 2: Fallback for known Gemma4 output variations.
    # Matches: <call>name{args}, call:name{args}, or bare call:name{args}<eos>
    # Only search outside `<|"|>...<|"|>` spans so an unclosed outer call
    # never causes `call:...{...}` text inside a quoted string argument to be
    # matched as a standalone tool call.
    fallback_prefix = re.compile(r"(?:<call>|(?:^|\s)call:)(\w+)\{")
    pos = 0
    for span_start, span_end in _unquoted_spans(text):
        if span_end <= pos:
            continue
        pos = max(pos, span_start)
        while pos < span_end:
            match = fallback_prefix.search(text, pos, span_end)
            if match is None:
                break
            name = match.group(1)
            extracted = _extract_braced_args(text, match.end() - 1)
            if extracted is None:
                pos = match.end()
                continue
            args_str, end_idx = extracted
            results.append(
                {
                    "name": name,
                    "arguments": _parse_tool_arguments(args_str),
                }
            )
            pos = end_idx

    return results


def has_tool_response_tag(text: str) -> bool:
    """Check if model output properly ends with a tool response tag.

    Some Gemma4 models sometimes emit `<eos>` instead of
    `<|tool_response>` after a tool call. This helper detects
    whether the model used the proper termination, so callers can
    decide whether to inject `<|tool_response>` into the next prompt.

    Args:
        text: Decoded model output text.

    Returns:
        `True` if the output ends with `<|tool_response>`
        (proper behavior), `False` otherwise.

    Example::

        >>> from vllm.tool_parsers.gemma4_utils import has_tool_response_tag
        >>> if not has_tool_response_tag(model_output):
        ...     # Model used <eos> instead — inject <|tool_response> manually
        ...     next_prompt = "<|tool_response>" + tool_result

    """
    stripped = text.rstrip()
    return stripped.endswith(_TOOL_RESPONSE_START_TAG)
