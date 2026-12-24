# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from transformers import GPT2Config

from vllm.config import ModelConfig, VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.inputs import TokensPrompt
from vllm.renderers.hf import HfRenderer


@pytest.fixture
def renderer(tmp_path: Path) -> Iterator[HfRenderer]:
    GPT2Config(architectures=["GPT2LMHeadModel"], vocab_size=100).save_pretrained(
        tmp_path
    )
    model_config = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True)
    r = HfRenderer(VllmConfig(model_config=model_config), tokenizer=None)
    yield r
    r.shutdown()


@pytest.mark.parametrize("bad_ids", [[100], [9999999], [-1], [1, 200]])
def test_process_tokens_rejects_out_of_vocab_ids(
    renderer: HfRenderer, bad_ids: list[int]
) -> None:
    prompt = TokensPrompt(prompt_token_ids=bad_ids)
    with pytest.raises(VLLMValidationError, match="out of vocabulary"):
        renderer._process_tokens(prompt)


@pytest.mark.parametrize("bad_ids", [[100], [9999999], [-1], [1, 200]])
def test_process_tokens_async_rejects_out_of_vocab_ids(
    renderer: HfRenderer, bad_ids: list[int]
) -> None:
    prompt = TokensPrompt(prompt_token_ids=bad_ids)
    with pytest.raises(VLLMValidationError, match="out of vocabulary"):
        asyncio.run(renderer._process_tokens_async(prompt))


def test_process_tokens_accepts_in_vocab_ids(renderer: HfRenderer) -> None:
    prompt = TokensPrompt(prompt_token_ids=[0, 42, 99])
    sync_res = renderer._process_tokens(prompt)
    async_res = asyncio.run(renderer._process_tokens_async(prompt))
    assert sync_res["prompt_token_ids"] == [0, 42, 99]
    assert async_res["prompt_token_ids"] == [0, 42, 99]
