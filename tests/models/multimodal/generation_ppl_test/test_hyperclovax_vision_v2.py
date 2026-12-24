# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.registry import HF_EXAMPLE_MODELS
from tests.models.utils import GenerateModelInfo
from tests.utils import large_gpu_mark
from vllm.transformers_utils.config import get_config

from .ppl_utils import vqa_ppl_test

# The checkpoint template expects image_url, but vqa_ppl_test supplies image.
# Use the single-image prefix rendered by the native template.
IMAGE_PLACEHOLDER = (
    '<|mime_start|>{"id": "image_00", "type": "image/jpeg", '
    '"filename": "image.jpg"}<|mime_end|>\n'
    "<|image_start|><|IMAGE_PAD|><|image_end|>"
)


# The 62 GiB of BF16 weights must fit in the harness's 0.7 memory budget.
@large_gpu_mark(min_gb=120)
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_ppl(hf_runner, vllm_runner, mm_device_do_normalize: bool):
    arch = "HCXVisionV2ForCausalLM"
    model = HF_EXAMPLE_MODELS.get_hf_info(arch)
    # Register the qwen2_5_vl_visual config alias before AutoTokenizer loads
    # the checkpoint's remote code on Transformers 5.
    config = get_config(
        model.default,
        revision=model.revision,
        trust_remote_code=model.trust_remote_code,
    )
    model_info = GenerateModelInfo(
        model.default,
        architecture=arch,
        revision=model.revision,
        trust_remote_code=model.trust_remote_code,
        dtype="bfloat16",
        image_token_id=config.image_token_id,
        image_placeholder=IMAGE_PLACEHOLDER,
        # Exclude the MIME and image start/end tokens.
        ignore_token_ids=[128052, 128053, 128056, 128057],
        # HF remote-code model in BF16 on the same 10,923 scored tokens as vLLM.
        hf_ppl=13.042191806391957,
    )
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
        vllm_extra_kwargs={"mm_device_do_normalize": mm_device_do_normalize},
    )
