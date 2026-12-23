# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

MODELS = [
    GenerateModelInfo("openbmb/MiniCPM-V-4_6", hf_ppl=135.6611328125),
    GenerateModelInfo("openbmb/MiniCPM-V-4.7-1B", hf_ppl=120.43061828613281),
    GenerateModelInfo("openbmb/MiniCPM-OCR-1.0", hf_ppl=51.22435760498047),
    # hf_ppl comes from the FP32 HF remote-code model on the inputs vLLM processes.
    GenerateModelInfo(
        "openbmb/MiniCPM-V-4",
        trust_remote_code=True,
        image_token_id=0,
        ignore_token_ids=[101, 102, 111, 112, 113, 114],
        image_placeholder="(<image>./</image>)",
        hf_ppl=14.363983154296875,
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
