# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo
from tests.utils import large_gpu_mark

from .ppl_utils import vqa_ppl_test

MODELS = [
    pytest.param(
        GenerateModelInfo(
            "RedHatAI/Llama-4-Scout-17B-16E-Instruct-quantized.w4a16",
            # <|patch|>, the image layout tokens, and the chat template's special
            # and role tokens.
            ignore_token_ids=[
                200092,
                200080,
                200081,
                200084,
                200085,
                200000,
                200005,
                200006,
                200008,
                1556,
                140680,
            ],
            # Transformers would decompress every int4 weight to bf16 (~202 GiB)
            # on the first forward, so hf_ppl decompresses one Linear at a time.
            hf_ppl=5.430027961730957,
        ),
        # ~65 GB of w4a16 weights must fit in the harness's 0.7 memory budget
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
