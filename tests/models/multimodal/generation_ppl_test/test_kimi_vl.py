# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.models.utils import GenerateModelInfo

from .ppl_utils import vqa_ppl_test

MODELS = [
    GenerateModelInfo(
        "moonshotai/Kimi-VL-A3B-Instruct",
        trust_remote_code=True,
        image_token_id=163605,
        image_placeholder="<|media_start|>image<|media_content|><|media_pad|><|media_end|>",
        # BF16 reference from the HF remote-code model with Transformers 4.53.3.
        hf_ppl=31.04245948791504,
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
        vllm_extra_kwargs={
            "mm_device_do_normalize": mm_device_do_normalize,
            "limit_mm_per_prompt": {"image": 1},
            # One 4K request fits in 512 MiB of KV cache on the 35 GB CI shard.
            "kv_cache_memory_bytes": 512 * 1024**2,
        },
    )
