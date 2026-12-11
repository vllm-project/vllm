# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

# <|img_row_*_col_*|>, <|img_thumbnail|>, <|image_start|> and <|image_end|>
# are image layout tokens.
MODELS = [
    GenerateModelInfo(
        "LiquidAI/LFM2-VL-450M",
        ignore_token_ids=list(range(397, 500)),
        hf_ppl=13.751879692077637,
    ),
]


@pytest.mark.parametrize("model_info", MODELS)
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_ppl(
    hf_runner,
    vllm_runner,
    model_info: GenerateModelInfo,
    mm_device_do_normalize: bool,
):
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
        vllm_extra_kwargs={"mm_device_do_normalize": mm_device_do_normalize},
    )
