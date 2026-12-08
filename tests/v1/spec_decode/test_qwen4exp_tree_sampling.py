# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams


def test_plain_greedy_tree_request():
    SamplingParams(temperature=0)._validate_tree_sampling()


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": 0.8},
        {"repetition_penalty": 1.1},
        {"frequency_penalty": 0.3},
        {"min_tokens": 4},
        {"thinking_token_budget": 2},
        {"allowed_token_ids": [1, 2]},
        {"logprobs": 0},
    ],
)
def test_tree_sampling_rejects_unsupported_requests(options):
    params = SamplingParams(**({"temperature": 0} | options))
    with pytest.raises(
        VLLMValidationError, match="Tree verification requires greedy sampling"
    ):
        params._validate_tree_sampling()
