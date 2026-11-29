# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Logprob token strings keep the leading space that SentencePiece's decode()
strips, whichever part of tokenizer.json holds the "▁" marker."""

from functools import partial

import pytest

from vllm import SamplingParams
from vllm.tokenizers import get_tokenizer
from vllm.tokenizers.detokenizer_utils import convert_ids_list_to_tokens

from ..models.utils import dummy_hf_overrides

# Older Llama-style tokenizer.json files keep the marker in the normalizer
# (Prepend + Replace) and have no pre_tokenizer.
NORMALIZER_MARKER = ["microsoft/Phi-3-mini-4k-instruct", "HuggingFaceH4/zephyr-7b-beta"]
# Newer ones keep it in a Metaspace pre_tokenizer.
PRE_TOKENIZER_MARKER = ["NousResearch/Llama-2-7b-chat-hf"]


@pytest.mark.parametrize("model", NORMALIZER_MARKER + PRE_TOKENIZER_MARKER)
def test_space_prefixed_piece_keeps_its_space(model):
    tokenizer = get_tokenizer(model)
    token_ids = tokenizer.convert_tokens_to_ids(["▁true", "true"])
    assert convert_ids_list_to_tokens(tokenizer, token_ids) == [" true", "true"]


def test_prompt_logprob_tokens_keep_spaces(vllm_runner):
    with vllm_runner(
        NORMALIZER_MARKER[0],
        load_format="dummy",
        hf_overrides=partial(dummy_hf_overrides, model_arch="Phi3ForCausalLM"),
        max_model_len=64,
        enforce_eager=True,
        kv_cache_memory_bytes=1 << 28,
    ) as vllm_model:
        (output,) = vllm_model.llm.generate(
            "The answer is true, not false.",
            SamplingParams(max_tokens=1, prompt_logprobs=0),
        )
    # The first prompt token has no logprob.
    tokens = [
        logprobs[token_id].decoded_token
        for logprobs, token_id in zip(
            output.prompt_logprobs[1:], output.prompt_token_ids[1:]
        )
    ]
    assert tokens == [" answer", " is", " true", ",", " not", " false", "."]
