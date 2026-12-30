# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

# <|VISION_START|> and <|VISION_END|> are image layout tokens.
MODELS = [
    GenerateModelInfo(
        "CohereLabs/North-Micro-Vision-Instruct",
        ignore_token_ids=[255028, 255029],
        hf_ppl=8.871999740600586,
    ),
]

# Cap each image at 1280 merged tokens (32x32 pixels each) to fit max_model_len.
MM_PROCESSOR_KWARGS = {
    "size": {"shortest_edge": 256 * 256, "longest_edge": 1280 * 32**2}
}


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
        mm_processor_kwargs=MM_PROCESSOR_KWARGS,
        vllm_extra_kwargs={"mm_device_do_normalize": mm_device_do_normalize},
    )


@pytest.mark.parametrize("model_info", MODELS)
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_ppl_cg(
    hf_runner,
    vllm_runner,
    model_info: GenerateModelInfo,
    mm_device_do_normalize: bool,
):
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
        mm_processor_kwargs=MM_PROCESSOR_KWARGS,
        vllm_extra_kwargs={
            "mm_device_do_normalize": mm_device_do_normalize,
            "compilation_config": {"cudagraph_mm_encoder": True},
        },
    )
