# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

# Qianfan-OCR subclasses InternVLChatModel and uses InternVL's image processor,
# and unlike the OpenGVLab checkpoints it loads with AutoModelForImageTextToText.
# The HF processor does not tile by default, so use a single tile in vLLM too.
# The other checkpoints need remote code that Transformers cannot load, so their
# prompts come from the tokenizer, and hf_ppl from the remote-code model on the
# inputs vLLM processes. <img> and </img> are image layout tokens.
MODELS = [
    (
        GenerateModelInfo(
            "baidu/Qianfan-OCR",
            hf_overrides={"max_dynamic_patch": 1},
            hf_ppl=16.454992294311523,
        ),
        None,
    ),
    (
        GenerateModelInfo(
            "h2oai/h2ovl-mississippi-800m",
            trust_remote_code=True,
            image_token_id=32002,
            ignore_token_ids=[32000, 32001],
            hf_ppl=10.54649797493718,
        ),
        "<image>",
    ),
    (
        GenerateModelInfo(
            "nvidia/Eagle2-1B",
            trust_remote_code=True,
            hf_overrides={"min_dynamic_patch": 1, "max_dynamic_patch": 12},
            image_token_id=151667,
            ignore_token_ids=[151665, 151666],
            hf_ppl=11.342517983007545,
        ),
        "<image>",
    ),
    (
        GenerateModelInfo(
            "nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1",
            trust_remote_code=True,
            image_token_id=128256,
            ignore_token_ids=[128257, 128258],
            hf_ppl=15.006861667834757,
        ),
        "<image>",
    ),
]


@pytest.mark.parametrize("model_info,image_placeholder", MODELS)
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_ppl(
    hf_runner,
    vllm_runner,
    model_info: GenerateModelInfo,
    image_placeholder: str | None,
    mm_device_do_normalize: bool,
):
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
        vllm_extra_kwargs={"mm_device_do_normalize": mm_device_do_normalize},
        image_placeholder=image_placeholder,
    )


@pytest.mark.parametrize("model_info,image_placeholder", MODELS)
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_ppl_cg(
    hf_runner,
    vllm_runner,
    model_info: GenerateModelInfo,
    image_placeholder: str | None,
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
        image_placeholder=image_placeholder,
    )
