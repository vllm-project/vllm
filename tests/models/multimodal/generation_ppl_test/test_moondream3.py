# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo
from tests.utils import large_gpu_mark
from vllm.transformers_utils.processors.moondream3 import Moondream3Processor

from .ppl_utils import vqa_ppl_test

MODELS = [
    pytest.param(
        GenerateModelInfo(
            "moondream/moondream3-preview",
            dtype="bfloat16",
            image_token_id=50,
            ignore_token_ids=[0, 1, 2, 3],
            hf_ppl=11.093574523925781,
        ),
        marks=[large_gpu_mark(min_gb=48)],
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
        processor=Moondream3Processor.from_pretrained(model_info.name),
        answer_as_string=True,
        vllm_extra_kwargs={
            "tokenizer_name": "moondream/starmie-v1",
            "mm_device_do_normalize": mm_device_do_normalize,
        },
    )
