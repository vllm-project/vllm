# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test


def test_ppl(hf_runner, vllm_runner):
    # Isaac's remote code requires Transformers 4.57. Score text tokens only,
    # excluding the image span in the reference TensorStream.
    model_info = GenerateModelInfo(
        "PerceptronAI/Isaac-0.2-2B-Preview",
        dtype="bfloat16",
        image_placeholder="<image>",
        image_token_id=151655,
        hf_ppl=6.284850597381592,
    )
    vqa_ppl_test(hf_runner, vllm_runner, model_info)
