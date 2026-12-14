# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial

import pytest
from PIL import Image

from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams

from ...utils import dummy_hf_overrides


@pytest.mark.core_model
@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_kimi_vl_generates_with_an_image_larger_than_the_batch_budget(vllm_runner):
    with vllm_runner(
        "moonshotai/Kimi-VL-A3B-Thinking-2506",
        revision="aa1730989e7558695b44ee493623e03bd325a994",
        trust_remote_code=True,
        load_format="dummy",
        enforce_eager=True,
        max_model_len=8192,
        max_num_batched_tokens=2048,
        max_num_seqs=1,
        enable_chunked_prefill=True,
        limit_mm_per_prompt={"image": 1},
        hf_overrides=partial(
            dummy_hf_overrides, model_arch="KimiVLForConditionalGeneration"
        ),
    ) as runner:
        llm = runner.llm
        image_token_id = llm.get_tokenizer().convert_tokens_to_ids("<|media_pad|>")
        (output,) = llm.generate(
            {
                "prompt": "<|media_start|>image<|media_content|>"
                "<|media_pad|><|media_end|>Describe the image.",
                "multi_modal_data": {"image": Image.new("RGB", (4000, 1000))},
            },
            SamplingParams(temperature=0, max_tokens=1),
        )

    assert output.prompt_token_ids.count(image_token_id) == 4257
    assert len(output.outputs[0].token_ids) == 1
