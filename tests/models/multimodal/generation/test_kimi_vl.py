# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from PIL import Image

from ....utils import large_gpu_mark

MODEL = "moonshotai/Kimi-VL-A3B-Instruct"
PROMPT = (
    "<|im_user|>user<|im_middle|>"
    "<|media_start|>image<|media_content|><|media_pad|><|media_end|>"
    "Describe this image.<|im_end|><|im_assistant|>assistant<|im_middle|>"
)
MAX_TOKENS = 16


@pytest.mark.core_model
@large_gpu_mark(min_gb=48)
def test_mm_device_do_normalize(vllm_runner):
    image = Image.new("RGB", (280, 280), color=(43, 127, 211))
    generated_ids = []

    for device_normalize in (False, True):
        with vllm_runner(
            MODEL,
            dtype="bfloat16",
            trust_remote_code=True,
            max_model_len=4096,
            max_num_seqs=1,
            gpu_memory_utilization=0.7,
            limit_mm_per_prompt={"image": 1},
            mm_device_do_normalize=device_normalize,
        ) as model:
            assert (
                model.llm.llm_engine.model_config.multimodal_config.mm_device_do_normalize
                is device_normalize
            )
            output_ids, _ = model.generate_greedy([PROMPT], MAX_TOKENS, images=[image])[
                0
            ]
            assert output_ids
            generated_ids.append(output_ids)

    assert generated_ids[0] == generated_ids[1]
