# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

MODELS = [
    GenerateModelInfo(
        "google/gemma-3n-E2B-it",
        # <start_of_image> and <end_of_image> are image layout tokens, and
        # <start_of_turn>, <end_of_turn>, user and model are chat turn tokens.
        ignore_token_ids=[255999, 262144, 105, 106, 2364, 4368],
        hf_ppl=10.971692085266113,
    ),
]


@pytest.mark.parametrize("model_info", MODELS)
def test_ppl(hf_runner, vllm_runner, model_info: GenerateModelInfo):
    vqa_ppl_test(hf_runner, vllm_runner, model_info)
