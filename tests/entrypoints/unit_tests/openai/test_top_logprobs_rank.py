# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses
from vllm.logprobs import append_logprobs_for_next_position, create_sample_logprobs


@pytest.mark.parametrize(
    ("token_ids", "logprobs_vals", "decoded_tokens", "rank", "expected"),
    [
        # Sampled token ("c") is outside top-2: must return ["a", "b"].
        ([30, 10, 20], [-2.0, -0.5, -1.0], ["c", "a", "b"], 3, ["a", "b"]),
        # Sampled token ("a") is inside top-2: output stays ["a", "b"].
        ([10, 20], [-0.5, -1.0], ["a", "b"], 1, ["a", "b"]),
    ],
)
def test_chat_and_responses_top_logprobs_filter_by_rank(
    token_ids: list[int],
    logprobs_vals: list[float],
    decoded_tokens: list[str],
    rank: int,
    expected: list[str],
):
    logprobs = create_sample_logprobs(flat_logprobs=False)
    append_logprobs_for_next_position(
        logprobs,
        token_ids=token_ids,
        logprobs=logprobs_vals,
        decoded_tokens=decoded_tokens,
        rank=rank,
        num_logprobs=2,
    )

    chat_serving = OpenAIServingChat.__new__(OpenAIServingChat)
    chat_serving.return_tokens_as_token_ids = False
    chat_out = chat_serving._create_chat_logprobs(
        token_ids=[token_ids[0]],
        top_logprobs=logprobs,
        tokenizer=None,
        num_output_top_logprobs=2,
    )
    assert chat_out.content is not None
    assert [t.token for t in chat_out.content[0].top_logprobs] == expected

    responses_serving = OpenAIServingResponses.__new__(OpenAIServingResponses)
    responses_serving.return_tokens_as_token_ids = False
    responses_serving.use_harmony = False
    resp_out = responses_serving._create_response_logprobs(
        token_ids=[token_ids[0]],
        logprobs=logprobs,
        tokenizer=None,
        top_logprobs=2,
    )
    assert [t.token for t in resp_out[0].top_logprobs] == expected


def test_chat_top_logprobs_negative_one_returns_all():
    logprobs = create_sample_logprobs(flat_logprobs=False)
    append_logprobs_for_next_position(
        logprobs,
        token_ids=[30, 10, 20],
        logprobs=[-2.0, -0.5, -1.0],
        decoded_tokens=["c", "a", "b"],
        rank=3,
        num_logprobs=2,
    )

    chat_serving = OpenAIServingChat.__new__(OpenAIServingChat)
    chat_serving.return_tokens_as_token_ids = False
    chat_out = chat_serving._create_chat_logprobs(
        token_ids=[30],
        top_logprobs=logprobs,
        tokenizer=None,
        num_output_top_logprobs=-1,
    )
    assert chat_out.content is not None
    assert [t.token for t in chat_out.content[0].top_logprobs] == ["c", "a", "b"]
