# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test


@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
@pytest.mark.parametrize("cudagraph_mm_encoder", [False, True])
def test_ppl(
    hf_runner, vllm_runner, mm_device_do_normalize: bool, cudagraph_mm_encoder: bool
):
    # Isaac's remote code requires Transformers 4.57. Score text tokens only,
    # excluding the image span in the reference TensorStream.
    model_info = GenerateModelInfo(
        "PerceptronAI/Isaac-0.2-2B-Preview",
        dtype="bfloat16",
        image_placeholder="<image>",
        image_token_id=151655,
        hf_ppl=6.284850597381592,
    )
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
        vllm_extra_kwargs={
            "mm_device_do_normalize": mm_device_do_normalize,
            "compilation_config": {"cudagraph_mm_encoder": cudagraph_mm_encoder},
        },
    )
