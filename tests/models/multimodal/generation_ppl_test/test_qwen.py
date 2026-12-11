# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo
from tests.utils import large_gpu_mark

from .ppl_utils import vqa_ppl_test

# <|vision_start|> and <|vision_end|> are image layout tokens.
MODELS = [
    (
        GenerateModelInfo(
            "Qwen/Qwen2-VL-2B-Instruct",
            ignore_token_ids=[151652, 151653],
            hf_ppl=7.6421356201171875,
        ),
        28,
        {},
    ),
    (
        GenerateModelInfo(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            ignore_token_ids=[151652, 151653],
            hf_ppl=18.106698989868164,
        ),
        28,
        {},
    ),
    (
        GenerateModelInfo(
            "Qwen/Qwen2.5-Omni-3B",
            image_token_id=151655,
            ignore_token_ids=[151652, 151653],
            hf_ppl=8.953783988952637,
        ),
        28,
        {},
    ),
    (
        GenerateModelInfo(
            "Qwen/Qwen3-VL-4B-Instruct",
            ignore_token_ids=[151652, 151653],
            hf_ppl=9.847906112670898,
        ),
        32,
        {},
    ),
    pytest.param(
        GenerateModelInfo(
            "Qwen/Qwen3-Omni-30B-A3B-Instruct",
            image_token_id=151655,
            ignore_token_ids=[151652, 151653],
            hf_ppl=5.7009782791137695,
        ),
        32,
        {},
        # ~66 GB of bf16 weights must fit in the harness's 0.7 memory budget
        marks=[large_gpu_mark(min_gb=120)],
    ),
    (
        GenerateModelInfo(
            "Qwen/Qwen3.5-4B",
            ignore_token_ids=[248053, 248054],
            hf_ppl=5.381141185760498,
        ),
        32,
        {"enable_prefix_caching": False},
    ),
    # hf_ppl comes from the HF model on the inputs vLLM processes.
    (
        GenerateModelInfo(
            "rednote-hilab/dots.ocr",
            trust_remote_code=True,
            image_token_id=151665,
            image_placeholder="<|img|><|imgpad|><|endofimg|>",
            hf_ppl=21.422902558055817,
        ),
        28,
        {},
    ),
    (
        GenerateModelInfo(
            "xlangai/OpenCUA-7B",
            revision="refs/pr/10",
            trust_remote_code=True,
            image_token_id=151664,
            image_placeholder="<|media_begin|>image<|media_content|><|media_placeholder|><|media_end|>",
            hf_ppl=35.174631611564386,
        ),
        28,
        {},
    ),
    (
        GenerateModelInfo(
            "LiquidAI/LFM3-VL-2B",
            image_token_id=125030,
            image_placeholder="<|vision_start|><|image|><|vision_end|>",
            hf_ppl=16.04661055057125,
        ),
        32,
        {},
    ),
]


def _pixel_factor(factor: int):
    """`factor = patch_size * merge_size` for Qwen models"""
    return {"min_pixels": factor**2, "max_pixels": 1280 * factor**2}


@pytest.mark.parametrize("model_info,factor,extra_kwargs", MODELS)
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_ppl(
    hf_runner,
    vllm_runner,
    model_info: GenerateModelInfo,
    factor: int,
    extra_kwargs: dict,
    mm_device_do_normalize: bool,
    aiter_config: str,
):
    if aiter_config == "aiter_on":
        # AITER RMSNorm rounds once, unlike HF; keep Inductor's bf16 casts so
        # the surrounding ops round like HF (see ROCm/aiter#2236).
        extra_kwargs = {
            **extra_kwargs,
            "compilation_config": {
                "inductor_compile_config": {"emulate_precision_casts": True}
            },
        }
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
        vllm_extra_kwargs={
            "mm_device_do_normalize": mm_device_do_normalize,
            **extra_kwargs,
        },
        mm_processor_kwargs=_pixel_factor(factor),
    )
