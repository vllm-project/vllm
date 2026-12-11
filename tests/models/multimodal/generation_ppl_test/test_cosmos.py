# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

# Transformers has no Alpamayo2-Edge class, so its hf_ppl comes from the `vlm.`
# weights loaded into Cosmos3EdgeForConditionalGeneration, as NVlabs/alpamayo2-edge
# does. vLLM masks the discrete trajectory tokens in compute_logits, as the
# reference does when generating, so that hf_ppl masks them too.
MODELS = [
    GenerateModelInfo("nvidia/Cosmos3-Edge", hf_ppl=28.73008155822754),
    GenerateModelInfo("nvidia/Alpamayo2-Edge", hf_ppl=831.1464233398438),
]

# Cap each image at 1280 merged tokens (32x32 pixels each) to fit max_model_len.
MM_PROCESSOR_KWARGS = {
    "size": {"shortest_edge": 256 * 256, "longest_edge": 1280 * 32**2}
}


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
        mm_processor_kwargs=MM_PROCESSOR_KWARGS,
        vllm_extra_kwargs={"mm_device_do_normalize": mm_device_do_normalize},
    )
