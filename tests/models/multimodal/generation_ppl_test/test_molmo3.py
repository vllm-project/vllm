# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

MODELS = [
    GenerateModelInfo(
        "allenai/Molmo3-4B",
        image_token_id=151938,
        # <im_start>, <im_end>, <im_col>, <low_res_im_start> and <im_low> are
        # image layout tokens.
        ignore_token_ids=[151936, 151937, 151939, 151940, 151942],
        hf_ppl=9.017658233642578,
    ),
]


@pytest.mark.parametrize("model_info", MODELS)
def test_ppl(hf_runner, vllm_runner, model_info: GenerateModelInfo):
    vqa_ppl_test(hf_runner, vllm_runner, model_info)
