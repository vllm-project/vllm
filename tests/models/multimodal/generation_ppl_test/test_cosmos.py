# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

# Transformers has no Alpamayo2-Edge class, so its hf_ppl comes from the `vlm.`
# weights loaded into Cosmos3EdgeForConditionalGeneration, as NVlabs/alpamayo2-edge
# does. vLLM masks the discrete trajectory tokens in compute_logits, as the
# reference does when generating, so that hf_ppl masks them too.
COSMOS3_EDGE = GenerateModelInfo("nvidia/Cosmos3-Edge", hf_ppl=20.70323371887207)
ALPAMAYO2_EDGE = GenerateModelInfo("nvidia/Alpamayo2-Edge", hf_ppl=720.4107015365857)

# Cap each image at 1280 merged tokens (32x32 pixels each) to fit max_model_len.
MM_PROCESSOR_KWARGS = {
    "size": {"shortest_edge": 256 * 256, "longest_edge": 1280 * 32**2}
}


@pytest.mark.parametrize(
    "model_info,mm_device_do_normalize",
    [(COSMOS3_EDGE, True), (COSMOS3_EDGE, False), (ALPAMAYO2_EDGE, False)],
)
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
        mm_processor_kwargs=MM_PROCESSOR_KWARGS,
        vllm_extra_kwargs={"mm_device_do_normalize": mm_device_do_normalize},
    )
