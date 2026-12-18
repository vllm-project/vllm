# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

MODELS = [
    GenerateModelInfo("HuggingFaceTB/SmolVLM2-2.2B-Instruct", hf_ppl=42.22697067260742),
]


@pytest.mark.parametrize("model_info", MODELS)
def test_ppl(
    hf_runner,
    vllm_runner,
    model_info: GenerateModelInfo,
):
    vqa_ppl_test(
        hf_runner,
        vllm_runner,
        model_info,
    )
