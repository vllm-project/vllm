# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.sampling_params import SamplingParams

from ...registry import HF_EXAMPLE_MODELS


@pytest.mark.core_model
def test_kanana_v_prompt_tokenization(vllm_runner):
    model_info = HF_EXAMPLE_MODELS.get_hf_info("KananaVForConditionalGeneration")
    with vllm_runner(
        model_info.default,
        revision="2e00ef13ccec2e99459a8eada18a1bfd05bff44b",
        trust_remote_code=model_info.trust_remote_code,
        enforce_eager=True,
        max_model_len=256,
        limit_mm_per_prompt={"image": 0},
    ) as runner:
        [output] = runner.llm.generate(
            "Hello world, how are you?", SamplingParams(temperature=0, max_tokens=1)
        )

    assert output.prompt_token_ids == [128000, 9906, 1917, 11, 1268, 527, 499, 30]
