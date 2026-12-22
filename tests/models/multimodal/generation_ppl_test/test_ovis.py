# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from transformers import AutoTokenizer

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

# hf_ppl comes from the remote-code model on the inputs vLLM processes.
MODELS = [
    GenerateModelInfo(
        "ATH-MaaS/Ovis2-1B",
        image_token_id=151655,
        image_placeholder="<image>",
        hf_ppl=13.644001754494811,
    ),
    GenerateModelInfo(
        "ATH-MaaS/Ovis2.5-2B",
        trust_remote_code=True,
        image_token_id=151655,
        hf_ppl=11.093679068140611,
    ),
    GenerateModelInfo(
        "ATH-MaaS/OvisOCR",
        trust_remote_code=True,
        image_token_id=151655,
        hf_ppl=19.973475569175864,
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
    processor = AutoTokenizer.from_pretrained(model_info.name)
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
        processor=processor,
        vllm_extra_kwargs={"mm_device_do_normalize": mm_device_do_normalize},
    )
