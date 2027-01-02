# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reasoning markers resolve to the token ids the model generates."""

from types import SimpleNamespace

import pytest

from tests.tokenizers_.test_ergo import ctrl, make_ergo_tokenizer
from vllm.config.reasoning import ReasoningConfig
from vllm.tokenizers.ergo import REASONING_END
from vllm.tokenizers.mistral import MistralTokenizer


def _ergo(tmp_path):
    tokenizer = make_ergo_tokenizer(tmp_path)
    return tokenizer, ctrl(tokenizer, 1), ctrl(tokenizer, 2), REASONING_END


def _magistral(tmp_path):
    tokenizer = MistralTokenizer.from_pretrained("mistralai/Magistral-Small-2509")
    instruct = tokenizer.instruct
    return tokenizer, instruct.BEGIN_THINK, instruct.END_THINK, "[/THINK]"


# These tokenizers' `encode()` spells their reasoning markers as text.
TOKENIZERS = [
    pytest.param("ergo", _ergo, id="ergo"),
    pytest.param("mistral", _magistral, id="mistral"),
]


def _initialized(monkeypatch, tokenizer, **kwargs) -> ReasoningConfig:
    monkeypatch.setattr(
        "vllm.config.reasoning.cached_tokenizer_from_config", lambda **_: tokenizer
    )
    config = ReasoningConfig(**kwargs)
    config.initialize_token_ids(SimpleNamespace())
    return config


@pytest.mark.parametrize(("parser", "load"), TOKENIZERS)
def test_special_token_markers_resolve_to_their_ids(
    parser, load, tmp_path, monkeypatch
):
    tokenizer, start, end, _ = load(tmp_path)
    config = _initialized(monkeypatch, tokenizer, reasoning_parser=parser)

    assert config.reasoning_start_token_ids == [start]
    assert config.reasoning_end_token_ids == [end]
    assert config.natural_reasoning_end_token_ids == [end]


@pytest.mark.parametrize(("parser", "load"), TOKENIZERS)
def test_end_string_with_a_lead_in_phrase_keeps_the_marker_id(
    parser, load, tmp_path, monkeypatch
):
    """`--reasoning-config` end strings may put a phrase before the marker."""
    tokenizer, _, end, end_str = load(tmp_path)
    config = _initialized(
        monkeypatch,
        tokenizer,
        reasoning_parser=parser,
        reasoning_end_str=f"Answer now.{end_str}",
    )

    phrase = tokenizer.encode("Answer now.", add_special_tokens=False)
    assert config.reasoning_end_token_ids == [*phrase, end]
    assert config.natural_reasoning_end_token_ids == [end]
