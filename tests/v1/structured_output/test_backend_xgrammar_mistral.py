# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""xgrammar backend with a Tekken Mistral tokenizer.

Some Tekken tokens hold only part of a UTF-8 character (pieces of emoji or
rare CJK characters). The grammar must see their real bytes, otherwise those
characters can never be generated under a constraint.
"""

import json
from pathlib import Path

import mistral_common
import pytest
from mistral_common.protocol.instruct.validator import ValidationMode
from transformers import MistralCommonBackend

from vllm.config import StructuredOutputsConfig, VllmConfig
from vllm.tokenizers.mistral import MistralTokenizer
from vllm.v1.structured_output.backend_types import StructuredOutputOptions
from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

pytestmark = pytest.mark.cpu_test

# Ships with mistral-common, so the test needs no download.
TEKKEN_PATH = Path(mistral_common.__file__).parent / "data" / "tekken_240911.json"


@pytest.fixture(scope="module")
def backend() -> XgrammarBackend:
    tokenizer = MistralTokenizer(
        MistralCommonBackend(tokenizer_path=str(TEKKEN_PATH), mode=ValidationMode.test)
    )
    assert tokenizer.is_tekken
    vllm_config = VllmConfig(
        structured_outputs_config=StructuredOutputsConfig(backend="xgrammar")
    )
    return XgrammarBackend(
        vllm_config, tokenizer=tokenizer, vocab_size=len(tokenizer.vocab)
    )


def _accepts(
    backend: XgrammarBackend, option: StructuredOutputOptions, spec: str, text: str
) -> bool:
    grammar = backend.compile_grammar(option, spec)
    token_ids = backend.tokenizer.encode(text, add_special_tokens=False)
    return grammar.accept_tokens("req", token_ids)


def test_emoji_is_split_into_partial_tokens(backend: XgrammarBackend):
    """Guard for the cases below: the emoji really needs partial tokens."""
    token_ids = backend.tokenizer.encode("😀", add_special_tokens=False)
    assert len(token_ids) > 1
    assert all("�" in backend.tokenizer.vocab[i] for i in token_ids)


@pytest.mark.parametrize(
    "option, spec, text",
    [
        pytest.param(StructuredOutputOptions.REGEX, "😀|no", "😀", id="regex"),
        pytest.param(
            StructuredOutputOptions.CHOICE,
            json.dumps(["👍 yes", "👎 no"]),
            "👍 yes",
            id="choice",
        ),
        pytest.param(
            StructuredOutputOptions.JSON,
            json.dumps({"enum": ["👍 yes", "👎 no"]}),
            '"👍 yes"',
            id="json-enum",
        ),
        pytest.param(
            StructuredOutputOptions.JSON,
            json.dumps({"const": "𠮷野家"}),
            '"𠮷野家"',
            id="json-const-rare-cjk",
        ),
        pytest.param(
            StructuredOutputOptions.JSON,
            json.dumps({"type": "string", "maxLength": 3}),
            '"😀😀😀"',
            id="json-max-length",
        ),
    ],
)
def test_partial_utf8_tokens_match_their_bytes(
    backend: XgrammarBackend, option: StructuredOutputOptions, spec: str, text: str
):
    assert _accepts(backend, option, spec, text)


@pytest.mark.parametrize(
    "option, spec, text",
    [
        pytest.param(
            StructuredOutputOptions.JSON,
            json.dumps({"type": "string", "maxLength": 2}),
            '"😀😀😀"',
            id="json-max-length",
        ),
        pytest.param(StructuredOutputOptions.REGEX, "😀", "😁", id="other-emoji"),
    ],
)
def test_partial_utf8_tokens_still_constrained(
    backend: XgrammarBackend, option: StructuredOutputOptions, spec: str, text: str
):
    assert not _accepts(backend, option, spec, text)


def test_json_string_cannot_end_inside_a_character(backend: XgrammarBackend):
    """A closing quote right after part of an emoji would be invalid UTF-8."""
    schema = json.dumps({"type": "string"})
    grammar = backend.compile_grammar(StructuredOutputOptions.JSON, schema)
    tokenizer = backend.tokenizer
    first_piece = tokenizer.encode("😀", add_special_tokens=False)[0]
    quote = tokenizer.encode('"', add_special_tokens=False)
    assert grammar.accept_tokens("req", quote + [first_piece])
    assert not grammar.accept_tokens("req", quote)


def test_ascii_json_unchanged(backend: XgrammarBackend):
    schema = json.dumps(
        {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}
    )
    assert _accepts(backend, StructuredOutputOptions.JSON, schema, '{"x": "Zürich"}')
