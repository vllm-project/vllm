# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`--quantization nvfp4_per_token` must stay close to BF16."""

import pytest

from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
    cutlass_fp4_supported,
)

from ..utils import check_logprobs_close

MODEL = "Qwen/Qwen3-8B"
MAX_MODEL_LEN = 1024
MAX_TOKENS = 4
NUM_LOG_PROBS = 8


@pytest.mark.skipif(not cutlass_fp4_supported(), reason="No native FP4 GEMM.")
@pytest.mark.quant_model
def test_nvfp4_per_token_logprobs(
    vllm_runner, quant_baseline_logprobs, example_prompts
):
    baseline = quant_baseline_logprobs(
        MODEL,
        example_prompts,
        max_model_len=MAX_MODEL_LEN,
        max_tokens=MAX_TOKENS,
        num_logprobs=NUM_LOG_PROBS,
    )
    with vllm_runner(
        MODEL, max_model_len=MAX_MODEL_LEN, quantization="nvfp4_per_token"
    ) as vllm_model:
        outputs = vllm_model.generate_greedy_logprobs(
            example_prompts, MAX_TOKENS, NUM_LOG_PROBS
        )
    check_logprobs_close(
        outputs_0_lst=baseline,
        outputs_1_lst=outputs,
        name_0="bf16",
        name_1="nvfp4_per_token",
    )
