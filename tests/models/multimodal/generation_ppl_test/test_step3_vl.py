# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo
from tests.utils import large_gpu_mark

from .ppl_utils import vqa_ppl_test

# Step3-VL-10B uses remote code that AutoModelForImageTextToText cannot load,
# so prompts come from the tokenizer and hf_ppl comes from the remote-code HF
# model (Step3VL10BForCausalLM) on the inputs vLLM processes. <im_start>
# (151680), <im_end> (151681), <patch_start> (151689), <patch_end> (151690),
# and <patch_newline> (151691) are image layout tokens.
MODELS = [
    pytest.param(
        GenerateModelInfo(
            "stepfun-ai/Step3-VL-10B",
            trust_remote_code=True,
            image_token_id=151679,
            ignore_token_ids=[151680, 151681, 151689, 151690, 151691],
            image_placeholder="<im_patch>",
            hf_ppl=8.738217353820801,
        ),
        # ~20 GiB of bf16 weights + encoder CUDAGraph pool need >24 GiB under
        # the harness's 0.7 memory budget.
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
        vllm_extra_kwargs={"mm_device_do_normalize": mm_device_do_normalize},
    )


@pytest.mark.parametrize("model_info", MODELS)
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
