# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

MODELS = [
    GenerateModelInfo(
        "PaddlePaddle/PaddleOCR-VL",
        # Image expansion takes some prompts past 4096 tokens.
        max_model_len=8192,
        hf_ppl=52.83525085449219,
    )
]


@pytest.mark.parametrize("model_info", MODELS)
@pytest.mark.parametrize("cudagraph_mm_encoder", [False, True])
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_ppl(
    hf_runner,
    vllm_runner,
    model_info: GenerateModelInfo,
    mm_device_do_normalize: bool,
    cudagraph_mm_encoder: bool,
):
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
        vllm_extra_kwargs={
            "mm_device_do_normalize": mm_device_do_normalize,
            "compilation_config": {"cudagraph_mm_encoder": cudagraph_mm_encoder},
        },
    )
