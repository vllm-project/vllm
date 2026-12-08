# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

# DeepSeek-VL2 has no chat_template in tokenizer_config.json and its HF remote
# code requires transformers <= 4.48, so hf_ppl is pinned from the HF
# remote-code model (vllm/deepseek-vl2-tiny, transformers 4.46.3) on the inputs
# vLLM processes.
_DEEPSEEK_VL2_CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'user' %}<|User|>: {{ m['content'] }}\n\n"
    "{% else %}<|Assistant|>: {{ m['content'] }}<｜end▁of▁sentence｜>"
    "{% endif %}{% endfor %}"
)

MODELS = [
    GenerateModelInfo(
        "deepseek-ai/deepseek-vl2-tiny",
        hf_overrides={"architectures": ["DeepseekVLV2ForCausalLM"]},
        image_token_id=128815,
        image_placeholder="<image>",
        hf_ppl=10.939013481140137,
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
        chat_template=_DEEPSEEK_VL2_CHAT_TEMPLATE,
    )


@pytest.mark.parametrize("model_info", MODELS)
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_ppl_cg(
    hf_runner,
    vllm_runner,
    model_info: GenerateModelInfo,
    mm_device_do_normalize: bool,
):
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
        vllm_extra_kwargs={
            "mm_device_do_normalize": mm_device_do_normalize,
            "compilation_config": {"cudagraph_mm_encoder": True},
        },
        chat_template=_DEEPSEEK_VL2_CHAT_TEMPLATE,
    )
