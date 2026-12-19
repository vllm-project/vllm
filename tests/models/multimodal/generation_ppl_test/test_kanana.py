# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

MODELS = [
    # hf_ppl comes from the HF model on the inputs vLLM processes.
    (
        GenerateModelInfo(
            "kakaocorp/kanana-1.5-v-3b-instruct",
            trust_remote_code=True,
            # Kanana-V's media token is text_config.eos_token_id + 1.
            image_token_id=128010,
            image_placeholder="<image>",
            hf_ppl=17.6232,
        ),
        None,
        False,
    ),
]


@pytest.mark.xfail(
    reason="Kanana-V tokenizer is broken on Transformers v5 (#75837)", strict=False
)
@pytest.mark.parametrize("model_info,mm_processor_kwargs,answer_as_string", MODELS)
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_ppl(
    hf_runner,
    vllm_runner,
    model_info: GenerateModelInfo,
    mm_processor_kwargs: dict | None,
    answer_as_string: bool,
    mm_device_do_normalize: bool,
):
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
        mm_processor_kwargs=mm_processor_kwargs,
        vllm_extra_kwargs={"mm_device_do_normalize": mm_device_do_normalize},
        answer_as_string=answer_as_string,
    )
