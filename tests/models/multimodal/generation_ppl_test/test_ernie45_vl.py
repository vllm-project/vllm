# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo
from tests.utils import large_gpu_mark

from .ppl_utils import vqa_ppl_test

# ERNIE-4.5-VL uses remote code that AutoModelForImageTextToText cannot load,
# so prompts come from the tokenizer and hf_ppl is pinned from the baseline
# run (mm_device_do_normalize=False). <|IMAGE_START|> (101304) and
# <|IMAGE_END|> (101305) are image layout tokens.
MODELS = [
    pytest.param(
        GenerateModelInfo(
            "baidu/ERNIE-4.5-VL-28B-A3B-PT",
            trust_remote_code=True,
            image_token_id=100295,
            ignore_token_ids=[101304, 101305],
            image_placeholder=(
                "Picture 1:<|IMAGE_START|><|image@placeholder|><|IMAGE_END|>"
            ),
            hf_ppl=9.22899055480957,
        ),
        # ~58 GiB of bf16 weights must fit in the harness's 0.7 memory budget
        marks=[large_gpu_mark(min_gb=120)],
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
        vllm_extra_kwargs={
            "mm_device_do_normalize": mm_device_do_normalize,
            "compilation_config": {"cudagraph_mm_encoder": True},
        },
    )
