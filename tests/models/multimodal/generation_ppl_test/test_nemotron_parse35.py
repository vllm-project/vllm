# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

TASK_PROMPT = (
    "</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>"
)
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}"
    "{{ message['content'] | replace('<pad>\\n', '<pad>" + TASK_PROMPT + "') }}"
    "{% else +%}\n{{ message['content'] }}{% endif %}"
    "{% endfor %}"
)
MODEL_INFO = GenerateModelInfo(
    "nvidia/Nemotron-3.5-Parse",
    revision="c06ae3d0360b0c7ad02dd2c8ca678eb8d379f423",
    trust_remote_code=True,
    architecture="RadioMBartPrefixForCausalLM",
    dtype="bfloat16",
    max_model_len=16384,
    image_token_id=1,
    image_placeholder="<pad>",
    hf_ppl=501.1178088542476,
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
        # The remote model slices away visual-prefix logits, so HF cannot
        # score the first text token that vLLM scores from the visual prefix.
        skip_first_text_token=True,
    )
