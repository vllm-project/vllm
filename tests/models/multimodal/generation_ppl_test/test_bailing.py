# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo
from tests.utils import large_gpu_mark, multi_gpu_marks

from .ppl_utils import vqa_ppl_test

# Transformers cannot load Ling-3.0-flash-VL (its auto_map references a
# modeling file absent from the repo), and the checkpoint is ~250 GB bf16, so
# compare the flag-on PPL against the flag-off vLLM PPL on the same inputs.
# <|vision_start|> (157158), <|vision_end|> (157159), <|video_start|> (157160),
# and <|video_end|> (157161) are image/video layout tokens.
MODELS = [
    pytest.param(
        GenerateModelInfo(
            "inclusionAI/Ling-3.0-flash-VL",
            trust_remote_code=True,
            max_model_len=8192,
            image_token_id=157157,
            ignore_token_ids=[157158, 157159, 157160, 157161],
        ),
        # ~250 GiB of bf16 weights; use TP=4 on a 4x141GB-class node.
        marks=[large_gpu_mark(min_gb=120), *multi_gpu_marks(num_gpus=4)],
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
        vllm_extra_kwargs={
            "tensor_parallel_size": 4,
            "mm_device_do_normalize": mm_device_do_normalize,
        },
        vllm_reference=True,
    )
