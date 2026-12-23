# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

MODELS = [
    (
        GenerateModelInfo(
            "lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct",
            trust_remote_code=True,
            image_token_id=151655,
            ignore_token_ids=[151652, 151653],
            image_placeholder="<|vision_start|><|image_pad|><|vision_end|>",
            hf_ppl=9.419480323791504,
        ),
        {"min_pixels": 28**2, "max_pixels": 1280 * 28**2},
    ),
    (
        GenerateModelInfo(
            "Open-Bee/Bee-8B-RL",
            trust_remote_code=True,
            max_model_len=8192,
            image_token_id=151669,
            hf_ppl=18.537376403808594,
        ),
        None,
    ),
    (
        GenerateModelInfo(
            "vllm/R-4B",
            trust_remote_code=True,
            dtype="float32",
            max_model_len=8192,
            image_token_id=151669,
            hf_ppl=53.5789909362793,
        ),
        None,
    ),
]


@pytest.mark.parametrize("model_info,mm_processor_kwargs", MODELS)
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_ppl(
    hf_runner,
    vllm_runner,
    model_info: GenerateModelInfo,
    mm_processor_kwargs: dict | None,
    mm_device_do_normalize: bool,
):
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
        mm_processor_kwargs=mm_processor_kwargs,
        vllm_extra_kwargs={"mm_device_do_normalize": mm_device_do_normalize},
    )
