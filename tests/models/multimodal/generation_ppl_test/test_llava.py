# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

MODELS = [
    (
        GenerateModelInfo("llava-hf/llava-1.5-7b-hf", hf_ppl=6.858606815338135),
        None,
        False,
    ),
    (
        GenerateModelInfo(
            "RedHatAI/pixtral-12b-FP8-dynamic",
            hf_ppl=6.500131123845241,
            # [IMG_BREAK] and [IMG_END]: image layout tokens the model is
            # never trained to predict.
            ignore_token_ids=[12, 13],
        ),
        {"size": {"longest_edge": 512}},
        True,
    ),
]


@pytest.mark.parametrize("model_info,mm_processor_kwargs,answer_as_string", MODELS)
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_ppl(
    hf_runner,
    vllm_runner,
    model_info: GenerateModelInfo,
    mm_processor_kwargs: dict | None,
    answer_as_string: bool,
    mm_device_do_normalize: bool,
):
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
        mm_processor_kwargs=mm_processor_kwargs,
        vllm_extra_kwargs={"mm_device_do_normalize": mm_device_do_normalize},
        answer_as_string=answer_as_string,
    )
