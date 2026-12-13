# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.config import DeviceConfig, StructuredOutputsConfig, VllmConfig
from vllm.tokenizers.qwen4 import Qwen4Tokenizer
from vllm.v1.structured_output.backend_types import StructuredOutputOptions
from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

REPO_ID = "Qwen/Qwen4-35B-A3B"
REVISION = "849378c8db0d4537b7c6731738147378729d8920"

JSON_SCHEMA = (
    '{"type": "object", "properties": {"city": {"type": "string"}},'
    ' "required": ["city"], "additionalProperties": false}'
)


@pytest.fixture(scope="module")
def tokenizer() -> Qwen4Tokenizer:
    return Qwen4Tokenizer.from_pretrained(REPO_ID, revision=REVISION)


def make_vllm_config() -> VllmConfig:
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        structured_outputs_config=StructuredOutputsConfig(backend="xgrammar"),
    )
    config.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen4_moe")
    )
    return config


def make_backend(tokenizer: Qwen4Tokenizer) -> XgrammarBackend:
    # model_type is not plamo3, so the backend must reach the
    # xgrammar_tokenizer_info hook rather than the plamo3-only
    # init_xgrammar branch or the from_huggingface fallback.
    return XgrammarBackend(
        make_vllm_config(),
        tokenizer=tokenizer,
        vocab_size=tokenizer.n_words,
    )


@pytest.mark.parametrize("value", ['"Tokyo"', '"東京都"', '"café ☕"'])
def test_qwen4_tokenizer_compiles_json_schema(tokenizer, value):
    """Regression test: XgrammarBackend must build from the native qwen4
    tokenizer via its xgrammar_tokenizer_info hook instead of
    TokenizerInfo.from_huggingface, which rejects the class outright
    (structured-output requests returned HTTP 500)."""
    backend = make_backend(tokenizer)
    grammar = backend.compile_grammar(StructuredOutputOptions.JSON, JSON_SCHEMA)
    token_ids = tokenizer.encode('{"city":' + value + "}", allow_special_tokens=False)
    assert token_ids
    assert grammar.accept_tokens("qwen4", token_ids)


def test_qwen4_grammar_rejects_control_token(tokenizer):
    """A control token must not be accepted inside grammar-constrained
    JSON text."""
    backend = make_backend(tokenizer)
    grammar = backend.compile_grammar(StructuredOutputOptions.JSON, JSON_SCHEMA)
    assert not grammar.accept_tokens("qwen4", [tokenizer.eos_token_id])
