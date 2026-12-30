# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.utils import multi_gpu_only
from vllm.platforms import current_platform

from ..utils import run_acceptance_length_eval

pytestmark = pytest.mark.skipif(not current_platform.is_xpu(), reason="XPU only")

GEMMA4_EXPECTED_ACCEPTANCE_LENGTHS = {
    "mt-bench": 2.28,
    "humaneval": 2.68,
    "gsm8k": 2.67 * 0.975,
}


# One case per dataset, so CI can run the datasets in different shards.
@multi_gpu_only(num_gpus=2)
@pytest.mark.parametrize("dataset", list(GEMMA4_EXPECTED_ACCEPTANCE_LENGTHS))
def test_gemma4_mtp_acceptance_lengths(dataset: str, vllm_runner):
    run_acceptance_length_eval(
        vllm_runner,
        spec_config={
            "model": "google/gemma-4-E4B-it",
            "tensor_parallel_size": 2,
            "speculative_config": {
                "method": "mtp",
                "model": "google/gemma-4-E4B-it-assistant",
                "num_speculative_tokens": 2,
                "max_model_len": 32768,
            },
            "max_model_len": 32768,
            "limit_mm_per_prompt": {"image": 0, "audio": 0},
            "disable_log_stats": False,
        },
        expected_acceptance_lengths={
            dataset: GEMMA4_EXPECTED_ACCEPTANCE_LENGTHS[dataset],
        },
        chat_template_kwargs={},
    )
