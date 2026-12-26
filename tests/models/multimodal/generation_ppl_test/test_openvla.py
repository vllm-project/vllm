# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo
from vllm.transformers_utils.chat_templates import get_chat_template_fallback_path

from .ppl_utils import vqa_ppl_test

MODEL_INFO = GenerateModelInfo(
    "openvla/openvla-7b",
    revision="47a0ec7fc4ec123775a391911046cf33cf9ed83f",
    trust_remote_code=True,
    architecture="OpenVLAForActionPrediction",
    hf_ppl=1062983744.0,
    image_token_id=32000,
    image_placeholder="",
    max_model_len=2048,
)
CHAT_TEMPLATE = (
    get_chat_template_fallback_path("openvla", MODEL_INFO.name).read_text()
    + "{%- for message in messages if message['role'] == 'assistant' -%}"
    + "{{- message['content'] -}}"
    + "{%- endfor -%}"
)


@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_ppl(hf_runner, vllm_runner, mm_device_do_normalize: bool):
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        MODEL_INFO,
        vllm_extra_kwargs={
            "enforce_eager": True,
            "mm_device_do_normalize": mm_device_do_normalize,
        },
        chat_template=CHAT_TEMPLATE,
    )
