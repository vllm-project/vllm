# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo
from tests.utils import large_gpu_mark
from vllm.platforms import current_platform

from .ppl_utils import vqa_ppl_test

# hf_ppl is the Transformers run on the same inputs. The chat template already
# starts with <|begin_of_text|>, so that run must not add a second one.
# ~56 GiB of bf16 weights must fit in the harness's 0.7 memory budget.
# Transformers scores this checkpoint ~1% lower on ROCm than on CUDA, so one
# pinned value cannot serve both platforms.
GLIMMER_HF_PPL = (
    15.199980735778809 if current_platform.is_rocm() else 15.344622611999512
)

MODELS = [
    pytest.param(
        GenerateModelInfo(
            "meta-models/Muse-Glimmer-30B",
            max_model_len=8192,
            hf_processor_kwargs={"add_special_tokens": False},
            hf_ppl=GLIMMER_HF_PPL,
        ),
        marks=[large_gpu_mark(min_gb=90)],
        id="muse-glimmer",
    ),
    pytest.param(
        GenerateModelInfo(
            "meta-models/Muse-Glimmer-1.5-30B",
            max_model_len=8192,
            hf_processor_kwargs={"add_special_tokens": False},
            hf_ppl=172.0885772705078,
        ),
        marks=[large_gpu_mark(min_gb=90)],
        id="muse-glimmer-1.5",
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
