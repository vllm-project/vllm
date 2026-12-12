# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo
from tests.utils import large_gpu_mark

from .ppl_utils import vqa_ppl_test

MODELS = [
    # hf_ppl comes from the HF model on the inputs vLLM processes.
    pytest.param(
        GenerateModelInfo(
            "microsoft/Phi-4-reasoning-vision-15B",
            revision="refs/pr/8",
            trust_remote_code=True,
            image_token_id=100256,
            image_placeholder="<image>",
            hf_ppl=2.886246875592059,
        ),
        # ~30 GB of bf16 weights must fit in the harness's 0.7 memory budget
        marks=[large_gpu_mark(min_gb=80)],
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
