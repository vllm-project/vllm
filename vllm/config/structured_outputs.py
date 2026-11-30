# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Literal, Self

import regex as re
from pydantic import model_validator

from vllm.config.utils import CompileFactors, config

StructuredOutputsBackend = Literal["auto", "xgrammar", "guidance", "outlines"]

_JSON_SEPARATOR_PATTERNS = (re.compile(r" *, *"), re.compile(r" *: *"))


@config
class StructuredOutputsConfig:
    """Dataclass which contains structured outputs config for the engine."""

    backend: StructuredOutputsBackend = "auto"
    """Which engine will be used for structured outputs (e.g. JSON schema,
    regex, etc) by default. With "auto", we will make opinionated choices
    based on request contents and what the backend libraries currently support,
    so the behavior is subject to change in each release."""
    disable_any_whitespace: bool = False
    """If `True`, JSON output contains no whitespace outside of strings except
    what `json_separators` contains. With the default separators the output is
    compact, e.g. `{"a":[1,2]}`. If `False`, the model may generate any
    whitespace between JSON tokens, which is still valid JSON. This is only
    supported for xgrammar and guidance backends."""
    json_separators: tuple[str, str] | None = None
    """Item and key separators enforced in JSON output when
    `disable_any_whitespace` is `True`, as in Python's
    `json.dumps(separators=...)`. For example, `[", ", ": "]` enforces
    `{"a": [1, 2], "b": true}`. The item separator is `,` and the key
    separator `:`, each with optional spaces around it. If `None`, `(",", ":")`
    is used. Some models produce worse output when a format they rarely saw in
    training is enforced. Requires `disable_any_whitespace`."""
    disable_additional_properties: bool = False
    """If `True`, the `guidance` backend will not use `additionalProperties`
    in the JSON schema. This is only supported for the `guidance` backend and
    is used to better align its behaviour with `outlines` and `xgrammar`."""
    reasoning_parser: str = ""
    """Select the reasoning parser depending on the model that you're using.
    This is used to parse the reasoning content into OpenAI API format."""
    reasoning_parser_plugin: str = ""
    """Path to a dynamically reasoning parser plugin that can be dynamically
    loaded and registered."""
    enable_in_reasoning: bool = False
    """Whether to use structured input for reasoning."""

    def compile_factors(self) -> CompileFactors:
        """This config does not affect the compiled graph.

        If a field starts affecting it, return
        `get_compile_factors(self, ignored_factors)` with every other field in
        `ignored_factors`.
        """
        return {}

    @model_validator(mode="after")
    def _validate_structured_output_config(self) -> Self:
        if self.disable_any_whitespace and self.backend not in ("xgrammar", "guidance"):
            raise ValueError(
                "disable_any_whitespace is only supported for "
                "xgrammar and guidance backends."
            )
        if self.disable_additional_properties and self.backend != "guidance":
            raise ValueError(
                "disable_additional_properties is only supported "
                "for the guidance backend."
            )
        if self.json_separators is not None:
            if not self.disable_any_whitespace:
                raise ValueError(
                    "json_separators requires disable_any_whitespace=True."
                )
            if not all(
                pattern.fullmatch(separator)
                for pattern, separator in zip(
                    _JSON_SEPARATOR_PATTERNS, self.json_separators
                )
            ):
                raise ValueError(
                    "json_separators must be `,` and `:`, each with optional "
                    f"spaces around it, got {self.json_separators!r}."
                )
        return self
