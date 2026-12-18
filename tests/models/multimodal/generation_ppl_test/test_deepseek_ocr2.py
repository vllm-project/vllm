# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

# DeepSeek-OCR-2 uses a plain prompt template (no chat_template in
# tokenizer_config.json) and its remote-code modeling file targets
# transformers 4.46.3, so hf_ppl is pinned from the HF remote-code model on the
# inputs vLLM processes.
PLAIN_CHAT_TEMPLATE = "{% for m in messages %}{{ m['content'] }}\n{% endfor %}"

MODELS = [
    GenerateModelInfo(
        "deepseek-ai/DeepSeek-OCR-2",
        image_token_id=128815,
        image_placeholder="<image>",
        hf_ppl=9.353226661682129,
    ),
]


@pytest.fixture(autouse=True)
def use_spawn_for_ocr2(monkeypatch):
    # vqa_ppl_test is decorated with @torch.inference_mode(); using spawn
    # avoids EngineCore inheriting inference_mode via fork and creating
    # pos_embed as an inference tensor (which lacks _version for
    # InterpolatedPosEmbed).
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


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
        chat_template=PLAIN_CHAT_TEMPLATE,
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
        chat_template=PLAIN_CHAT_TEMPLATE,
    )
