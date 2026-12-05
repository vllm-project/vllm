# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LFM2 passes per-head [num_tokens, num_heads, head_size] query/key to the
rotary embedding; in eager mode the CPU backend runs the rotary_embedding
custom op on them."""

import pytest

from vllm.platforms import current_platform

from ...utils import check_logprobs_close

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

MODEL = "LiquidAI/LFM2-350M"


@pytest.mark.cpu_model
def test_lfm2_eager_matches_hf(hf_runner, vllm_runner, example_prompts) -> None:
    max_tokens, num_logprobs = 32, 5
    with hf_runner(MODEL) as hf_model:
        hf_outputs = hf_model.generate_greedy_logprobs_limit(
            example_prompts, max_tokens, num_logprobs
        )
    with vllm_runner(MODEL, enforce_eager=True, max_num_seqs=1) as vllm_model:
        vllm_outputs = vllm_model.generate_greedy_logprobs(
            example_prompts, max_tokens, num_logprobs
        )
    check_logprobs_close(
        outputs_0_lst=hf_outputs,
        outputs_1_lst=vllm_outputs,
        name_0="hf",
        name_1="vllm",
    )
