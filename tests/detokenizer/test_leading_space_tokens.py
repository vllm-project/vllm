# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Logprob token strings keep the leading space that SentencePiece's decode()
strips, whichever part of tokenizer.json holds the "▁" marker."""

from functools import partial

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, normalizers
from transformers import TokenizersBackend

from vllm import SamplingParams
from vllm.tokenizers import get_tokenizer
from vllm.tokenizers.detokenizer_utils import (
    convert_ids_list_to_tokens,
    get_leading_space_marker,
)
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest
from vllm.v1.engine.logprobs import LogprobsProcessor
from vllm.v1.outputs import LogprobsLists

from ..models.utils import dummy_hf_overrides

# Older Llama-style tokenizer.json files keep the marker in the normalizer
# (Prepend + Replace) and have no pre_tokenizer.
NORMALIZER_MARKER = ["microsoft/Phi-3-mini-4k-instruct", "HuggingFaceH4/zephyr-7b-beta"]
# Newer ones keep it in a Metaspace pre_tokenizer.
PRE_TOKENIZER_MARKER = ["NousResearch/Llama-2-7b-chat-hf"]
# One model of each layout, with the architecture to load its dummy weights.
ENGINE_MODELS = [
    (NORMALIZER_MARKER[0], "Phi3ForCausalLM"),
    (PRE_TOKENIZER_MARKER[0], "LlamaForCausalLM"),
]


def _dummy_runner(vllm_runner, model, model_arch, **kwargs):
    return vllm_runner(
        model,
        load_format="dummy",
        hf_overrides=partial(dummy_hf_overrides, model_arch=model_arch),
        max_model_len=64,
        enforce_eager=True,
        kv_cache_memory_bytes=1 << 28,
        **kwargs,
    )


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
    with _dummy_runner(vllm_runner, *ENGINE_MODELS[0]) as vllm_model:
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


@pytest.mark.parametrize(("model", "model_arch"), ENGINE_MODELS)
def test_sampled_tokens_spell_out_text_after_bos_only_prompt(
    vllm_runner, model, model_arch
):
    """/v1/completions advances text_offset by each token's length, so the
    sampled tokens must spell out the output text. After a BOS-only prompt
    the first one starts the text, where decode() drops its space."""
    tokenizer = get_tokenizer(model)
    bos_only = {"prompt_token_ids": [tokenizer.bos_token_id]}
    params = dict(
        max_tokens=3,
        logprobs=1,
        temperature=0.0,
        allowed_token_ids=[tokenizer.convert_tokens_to_ids("▁true")],
    )
    # Processed logprobs make the top-1 candidate the sampled token too, so
    # each position holds that token twice, as greedy sampling usually does.
    with _dummy_runner(
        vllm_runner, model, model_arch, logprobs_mode="processed_logprobs"
    ) as vllm_model:
        outputs = vllm_model.llm.generate(
            [
                bos_only,
                bos_only,
                "Hello",
                # Special tokens only: no text either.
                {"prompt_token_ids": [tokenizer.bos_token_id, tokenizer.eos_token_id]},
                # decode() strips the prompt's own space, not the token's.
                " ",
            ],
            [
                SamplingParams(**params),
                # "<s>" then stays in the decoded context, so the text keeps
                # the space.
                SamplingParams(**params, skip_special_tokens=False),
                SamplingParams(**params),
                SamplingParams(**params),
                SamplingParams(**params),
            ],
        )
    texts_and_tokens = []
    for output in outputs:
        (completion,) = output.outputs
        tokens = [
            logprobs[token_id].decoded_token
            for logprobs, token_id in zip(completion.logprobs, completion.token_ids)
        ]
        texts_and_tokens.append((completion.text, tokens))
    assert texts_and_tokens == [
        ("true true true", ["true", " true", " true"]),
        (" true true true", [" true", " true", " true"]),
        (" true true true", [" true", " true", " true"]),
        ("true true true", ["true", " true", " true"]),
        (" true true true", [" true", " true", " true"]),
    ]


@pytest.mark.parametrize(
    ("prompt", "sampled", "expected"),
    [
        # A skipped special token adds no text, so the next token starts it.
        pytest.param(["<s>"], ["</s>", "▁true"], ["</s>", "true"], id="special"),
        # So does a lone "▁": decode() strips its space before the digit.
        pytest.param(["<s>"], ["▁", "2"], ["", "2"], id="lone_marker"),
        # Prompt embeds have no ids: the text starts with the output.
        pytest.param(None, ["▁true", "▁true"], ["true", " true"], id="embeds"),
        # Two lone "▁" decode to a space together: the text has started.
        pytest.param(["<s>", "▁", "▁"], ["▁true"], [" true"], id="space_prompt"),
    ],
)
def test_sampled_tokens_up_to_text_start(prompt, sampled, expected):
    """Each sampled token gets the text it adds while the text is empty. The
    other candidate keeps the space that tells it apart in top_logprobs."""
    tokenizer = get_tokenizer(PRE_TOKENIZER_MARKER[0])
    prompt_ids = None if prompt is None else tokenizer.convert_tokens_to_ids(prompt)
    sampled_ids = tokenizer.convert_tokens_to_ids(sampled)
    other = tokenizer.convert_tokens_to_ids("▁false")
    request = EngineCoreRequest(
        request_id="r",
        prompt_token_ids=prompt_ids,
        mm_features=None,
        sampling_params=SamplingParams(logprobs=1),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        prompt_embeds=torch.zeros(2, 8) if prompt is None else None,
    )
    processor = LogprobsProcessor.from_new_request(tokenizer, request)
    processor.update_from_output(
        EngineCoreOutput(
            request_id="r",
            new_token_ids=sampled_ids,
            new_logprobs=LogprobsLists(
                logprob_token_ids=np.array([[t, other] for t in sampled_ids]),
                logprobs=np.zeros((len(sampled_ids), 2), dtype=np.float32),
                sampled_token_ranks=np.ones(len(sampled_ids), dtype=np.int64),
            ),
        )
    )
    assert processor.logprobs is not None
    assert [
        [logprob.decoded_token for logprob in position.values()]
        for position in processor.logprobs
    ] == [[token, " false"] for token in expected]
