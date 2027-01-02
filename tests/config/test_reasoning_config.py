# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`ReasoningConfig` resolves its markers to the tokens the model generates."""

import pytest

from tests.config_utils import create_test_model_config
from vllm.config.reasoning import ReasoningConfig
from vllm.tokenizers.mistral import MistralTokenizer

MISTRAL = "mistralai/Magistral-Small-2509"


@pytest.fixture(scope="module")
def tokenizer() -> MistralTokenizer:
    return MistralTokenizer.from_pretrained(MISTRAL)


def _initialized(**kwargs) -> ReasoningConfig:
    config = ReasoningConfig(**kwargs)
    model_config = create_test_model_config(
        tokenizer=MISTRAL, tokenizer_mode="mistral", skip_tokenizer_init=False
    )
    config.initialize_token_ids(model_config)
    return config


def test_mistral_markers_are_special_tokens(tokenizer):
    """Otherwise the thinking budget waits for text that the model never writes."""
    config = _initialized(reasoning_parser="mistral")

    assert config.reasoning_start_token_ids == [tokenizer.instruct.BEGIN_THINK]
    assert config.reasoning_end_token_ids == [tokenizer.instruct.END_THINK]
    assert config.natural_reasoning_end_token_ids == [tokenizer.instruct.END_THINK]


def test_text_around_a_mistral_marker_is_encoded(tokenizer):
    """The forced end may have a phrase before the marker that ends reasoning."""
    config = _initialized(
        reasoning_parser="mistral", reasoning_end_str="Time is up.[/THINK]\n"
    )

    assert config.reasoning_end_token_ids == [
        *tokenizer.encode("Time is up.", add_special_tokens=False),
        tokenizer.instruct.END_THINK,
        *tokenizer.encode("\n", add_special_tokens=False),
    ]
    assert config.natural_reasoning_end_token_ids == [tokenizer.instruct.END_THINK]


def test_other_markers_are_text_for_mistral(tokenizer):
    """`convert_tokens_to_ids` gives the unknown token for them."""
    config = _initialized(reasoning_start_str="<think>", reasoning_end_str="</think>")

    assert config.reasoning_start_token_ids == tokenizer.encode(
        "<think>", add_special_tokens=False
    )
    assert config.reasoning_end_token_ids == tokenizer.encode(
        "</think>", add_special_tokens=False
    )
