# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

MODELS = [
    GenerateModelInfo("llava-hf/llava-v1.6-mistral-7b-hf", hf_ppl=7.228404998779297),
    GenerateModelInfo("ibm-granite/granite-vision-4.1-4b", hf_ppl=16.502546310424805),
    GenerateModelInfo("ibm-granite/granite-vision-5.0-4b", hf_ppl=16.169631958007812),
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
