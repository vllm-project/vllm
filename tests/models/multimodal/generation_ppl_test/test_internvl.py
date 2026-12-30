# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo
from tests.utils import large_gpu_mark

from .ppl_utils import vqa_ppl_test

# Qianfan-OCR subclasses InternVLChatModel and uses InternVL's image processor,
# and unlike the OpenGVLab checkpoints it loads with AutoModelForImageTextToText.
# Both sides score a single tile: max_dynamic_patch for vLLM, crop_to_patches
# for the hf_ppl run, which the vLLM override cannot reach.
# The other checkpoints need remote code that Transformers cannot load, so their
# prompts come from the tokenizer, and hf_ppl from the remote-code model on the
# inputs vLLM processes. <img> and </img> are image layout tokens.
CG_MODELS = [
    GenerateModelInfo(
        "baidu/Qianfan-OCR",
        hf_overrides={"max_dynamic_patch": 1},
        hf_processor_kwargs={"crop_to_patches": False},
        ignore_token_ids=[151669, 151670],
        hf_ppl=12.814079284667969,
    ),
    GenerateModelInfo(
        "h2oai/h2ovl-mississippi-800m",
        trust_remote_code=True,
        image_token_id=32002,
        ignore_token_ids=[32000, 32001],
        image_placeholder="<image>",
        hf_ppl=8.827931605789008,
    ),
    GenerateModelInfo(
        "nvidia/Eagle2-1B",
        trust_remote_code=True,
        hf_overrides={"min_dynamic_patch": 1, "max_dynamic_patch": 12},
        image_token_id=151667,
        ignore_token_ids=[151665, 151666],
        image_placeholder="<image>",
        hf_ppl=10.273707664891306,
    ),
    GenerateModelInfo(
        "nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1",
        trust_remote_code=True,
        image_token_id=128256,
        ignore_token_ids=[128257, 128258],
        image_placeholder="<image>",
        hf_ppl=12.267479585461125,
    ),
]

# Skywork-R1V does not implement SupportsEncoderCudaGraph.
MODELS = [
    *CG_MODELS,
    pytest.param(
        GenerateModelInfo(
            "Skywork/Skywork-R1V-38B",
            trust_remote_code=True,
            image_token_id=151667,
            ignore_token_ids=[151665, 151666],
            image_placeholder="<image>",
            hf_ppl=8.305479049682617,
        ),
        # ~72 GiB of bf16 weights must fit in the harness's 0.7 memory budget.
        marks=[large_gpu_mark(min_gb=120)],
        id="skywork-r1v",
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


@pytest.mark.parametrize("model_info", CG_MODELS)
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
