# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial

import pytest
from PIL import Image

from vllm import SamplingParams

from ...utils import dummy_hf_overrides


@pytest.mark.core_model
def test_isaac_images_fit_encoder_cache(vllm_runner):
    with vllm_runner(
        "PerceptronAI/Isaac-0.2-2B-Preview",
        load_format="dummy",
        enforce_eager=True,
        enable_chunked_prefill=True,
        max_model_len=1024,
        max_num_batched_tokens=256,
        max_num_seqs=1,
        limit_mm_per_prompt={"image": 1},
        hf_overrides=partial(
            dummy_hf_overrides,
            model_arch="IsaacForConditionalGeneration",
            exist_overrides={
                "vision_max_num_patches": 1024,
                "vision_min_num_patches": 64,
            },
        ),
    ) as runner:
        image_id = runner.llm.get_tokenizer().convert_tokens_to_ids("<|image_pad|>")
        outputs = runner.llm.generate(
            [
                {
                    "prompt": "<image>Describe.",
                    "multi_modal_data": {"image": Image.new("RGB", (n, n))},
                }
                for n in (768, 64)
            ],
            SamplingParams(temperature=0, max_tokens=1),
        )

    assert [out.prompt_token_ids.count(image_id) for out in outputs] == [256, 16]
