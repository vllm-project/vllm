# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

MODELS = [
    (
        GenerateModelInfo(
            "zai-org/GLM-OCR",
            # <|begin_of_image|> and <|end_of_image|> are image layout tokens.
            ignore_token_ids=[59256, 59257],
            hf_ppl=11.212827682495117,
        ),
        28,
    ),
]


def _pixel_size(factor: int):
    # Match max image token size with qwen's PPL test
    return {
        "size": {
            "shortest_edge": 2 * factor**2,
            "longest_edge": 2 * 1280 * factor**2,
        }
    }


@pytest.mark.parametrize("model_info,factor", MODELS)
def test_ppl(
    hf_runner,
    vllm_runner,
    model_info: GenerateModelInfo,
    factor: int,
):
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
        mm_processor_kwargs=_pixel_size(factor),
    )
