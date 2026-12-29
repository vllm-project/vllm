# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

# BLIP-2 has no chat template; use the prompt format of its model card.
BLIP2_CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'user' %}Question: {{ m['content'][-1]['text'] }} Answer:"
    "{% else %} {{ m['content'] }}{% endif %}{% endfor %}"
)

MODELS = [
    GenerateModelInfo(
        "Salesforce/blip2-opt-2.7b",
        image_token_id=50265,
        max_model_len=2048,
        hf_ppl=8.679035186767578,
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
        answer_as_string=True,
        chat_template=BLIP2_CHAT_TEMPLATE,
    )
