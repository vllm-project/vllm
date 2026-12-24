# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Logprob token strings keep the leading space that SentencePiece's decode()
strips, whichever part of tokenizer.json holds the "▁" marker."""

from functools import partial

import pytest
from tokenizers import Tokenizer, decoders, models, normalizers
from transformers import TokenizersBackend

from vllm import SamplingParams
from vllm.tokenizers import get_tokenizer
from vllm.tokenizers.detokenizer_utils import (
    convert_ids_list_to_tokens,
    get_leading_space_marker,
)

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


def test_id_missing_from_tokenizer_keeps_decoded_string():
    # The model has 32064 vocabulary ids and the tokenizer stops at 32010, so
    # full-vocabulary logprobs can hold an id that has no raw token.
    tokenizer = get_tokenizer(NORMALIZER_MARKER[0])
    missing_id = 32063
    assert tokenizer.convert_ids_to_tokens([missing_id]) == [None]
    token_ids = [missing_id, tokenizer.convert_tokens_to_ids("▁true")]
    assert convert_ids_list_to_tokens(tokenizer, token_ids) == ["", " true"]


@pytest.mark.parametrize(
    ("decoder", "marker", "tokens"),
    [
        # decode() turns the marker into a space and strips it: restore it.
        pytest.param(
            decoders.Sequence([decoders.Replace("▁", " "), decoders.Strip(" ", 1, 0)]),
            "▁",
            [" ", " a", "a"],
            id="replace_then_strip",
        ),
        # No decoder: the marker stays literal, so no space was dropped.
        pytest.param(None, None, ["▁", "▁a", "a"], id="no_decoder"),
        # Strip runs before Replace makes the space, so decode() keeps it.
        pytest.param(
            decoders.Sequence([decoders.Strip(" ", 1, 0), decoders.Replace("▁", " ")]),
            None,
            [" ", " a", "a"],
            id="strip_then_replace",
        ),
        # A step between Replace and Strip rewrites the space, so decode()
        # keeps the text: not a layout that strips a marker's space.
        pytest.param(
            decoders.Sequence(
                [
                    decoders.Replace("▁", " "),
                    decoders.Replace(" ", "_"),
                    decoders.Strip(" ", 1, 0),
                ]
            ),
            None,
            ["_", "_a", "a"],
            id="replace_rewrite_strip",
        ),
    ],
)
def test_prepend_marker_needs_a_decoder_that_strips_it(decoder, marker, tokens):
    vocab = {"<unk>": 0, "▁": 1, "a": 2, "▁a": 3}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[("▁", "a")], unk_token="<unk>"))
    backend.normalizer = normalizers.Sequence(
        [normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")]
    )
    if decoder is not None:
        backend.decoder = decoder
    tokenizer = TokenizersBackend(tokenizer_object=backend, unk_token="<unk>")
    assert get_leading_space_marker(tokenizer) == marker
    assert convert_ids_list_to_tokens(tokenizer, [1, 3, 2]) == tokens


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
