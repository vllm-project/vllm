# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from vllm import SamplingParams
from vllm.logprobs import FlatLogprobs, LogprobsArrays

MODELS = ["distilbert/distilgpt2"]
MAX_TOKENS = 5
NUM_TOP_LOGPROBS = 5
NUM_PROMPT_LOGPROBS = 7


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("dtype", ["half"])
@pytest.mark.parametrize("greedy", [True, False])
@pytest.mark.parametrize("logprobs_format", ["arrays", "objects"])
def test_ranks(
    vllm_runner,
    model,
    dtype,
    greedy,
    logprobs_format,
    example_prompts,
):
    with vllm_runner(model, dtype=dtype, max_logprobs=-1) as vllm_model:
        tokenizer = vllm_model.llm.get_tokenizer()
        example_prompt_tokens = [tokenizer.encode(prompt) for prompt in example_prompts]
        sampling_params = SamplingParams(
            temperature=0.0 if greedy else 1.0,
            top_p=1.0,
            max_tokens=MAX_TOKENS,
            logprobs=NUM_TOP_LOGPROBS,
            prompt_logprobs=NUM_PROMPT_LOGPROBS,
            logprobs_format=logprobs_format,
        )
        arrays = logprobs_format == "arrays"
        results = vllm_model.generate_w_logprobs(example_prompts, sampling_params)
        if arrays:
            # logprobs=-1 gives k = vocab size columns.
            [[_, _, whole_vocab]] = vllm_model.generate_w_logprobs(
                example_prompts[:1],
                SamplingParams(
                    max_tokens=2, ignore_eos=True, logprobs=-1, logprobs_format="arrays"
                ),
            )
            vocab_size = vllm_model.llm.llm_engine.model_config.get_vocab_size()
            assert whole_vocab.token_ids.shape == (2, vocab_size)

    assert len(results) == len(example_prompt_tokens)
    for result, prompt_tokens in zip(results, example_prompt_tokens):
        decode_tokens, _, decode_logprobs, prompt_logprobs = result

        # Ensure the return type of logprobs is accurate
        assert isinstance(prompt_logprobs, FlatLogprobs if arrays else list)
        assert isinstance(decode_logprobs, LogprobsArrays if arrays else list)

        ########################
        # Check prompt logprobs
        ########################
        assert len(prompt_tokens) == len(prompt_logprobs)
        # No logprob for first prompt token
        assert not prompt_logprobs[0]
        for token, logprobs in zip(prompt_tokens[1:], prompt_logprobs[1:]):
            # Ensure logprobs of prompt token is always returned
            logprob = logprobs.get(token)
            assert logprob is not None
            assert logprob.rank >= 1
            # Ensure # of returned logprobs should be
            # either NUM_PROMPT_LOGPROBS or NUM_PROMPT_LOGPROBS+1
            assert NUM_PROMPT_LOGPROBS <= len(logprobs) <= NUM_PROMPT_LOGPROBS + 1
            # Ensure top NUM_PROMPT_LOGPROBS is always extracted
            assert set(range(1, NUM_PROMPT_LOGPROBS + 1)).issubset(
                {logprob.rank for logprob in logprobs.values()}
            )

        ########################
        # Check sample logprobs
        ########################
        if arrays:
            assert decode_logprobs.sampled.shape == (len(decode_tokens),)
            assert decode_logprobs.token_ids.shape == (
                len(decode_tokens),
                NUM_TOP_LOGPROBS,
            )
            if greedy:
                # The sampled token is the top-1 alternative.
                assert decode_logprobs.token_ids[:, 0].tolist() == decode_tokens
                np.testing.assert_array_equal(
                    decode_logprobs.sampled, decode_logprobs.logprobs[:, 0]
                )
            continue
        assert len(decode_tokens) == len(decode_logprobs)
        for token, logprobs in zip(decode_tokens, decode_logprobs):
            # Ensure logprobs of chosen token is always returned
            logprob = logprobs.get(token)
            assert logprob is not None
            if greedy:
                # For greedy sampling, all chosen logprob should be top ranked
                assert logprob.rank == 1
            else:
                assert logprob.rank >= 1
            # Ensure # of returned logprobs should be
            # either NUM_TOP_LOGPROBS or NUM_TOP_LOGPROBS+1
            assert NUM_TOP_LOGPROBS <= len(logprobs) <= NUM_TOP_LOGPROBS + 1
            # Ensure top NUM_TOP_LOGPROBS logprobs is always extracted
            assert set(range(1, NUM_TOP_LOGPROBS + 1)).issubset(
                {logprob.rank for logprob in logprobs.values()}
            )
