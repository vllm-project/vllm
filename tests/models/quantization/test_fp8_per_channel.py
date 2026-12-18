# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""E2E tests for online FP8 per-channel quantization.

Loads a BF16 model with `--quantization fp8_per_channel` (online
quantization) and compares log-probabilities against the same model served in
BF16 without quantization.  This exercises the full pipeline: config parsing,
`Fp8PtpcOnlineLinearMethod`, `Fp8PtpcOnlineMoEMethod`, weight
loading, online quantization / shuffling, and inference.

`example_prompts` is a pytest fixture (from conftest.py) that loads 8
diverse prompts from `tests/prompts/example.txt`.
"""

import pytest

from tests.quantization.utils import is_quant_method_supported
from vllm.platforms import current_platform

from ..utils import check_logprobs_close

# Small MoE models that fit on a single GPU and exercise both linear + MoE,
# one per modeling backend.
MOE_MODEL = "ibm-granite/granite-3.0-1b-a400m-base"
TRANSFORMERS_MOE_MODEL = "allenai/OLMoE-1B-7B-0125-Instruct"
# Small dense model (no MoE) to validate the linear-only path.
DENSE_MODEL = "Qwen/Qwen3-0.6B"

MAX_MODEL_LEN = 1024
MAX_TOKENS = 4


@pytest.mark.skipif(
    not is_quant_method_supported("fp8"),
    reason="fp8 is not supported on this GPU type.",
)
@pytest.mark.quant_model
@pytest.mark.parametrize(
    ("model", "num_logprobs"),
    [
        (DENSE_MODEL, 8),
        (MOE_MODEL, 16 if current_platform.is_rocm() else 8),
        (TRANSFORMERS_MOE_MODEL, 8),
    ],
    ids=["dense", "moe", "moe_transformers"],
)
def test_fp8_per_channel_logprobs(
    vllm_runner,
    quant_baseline_logprobs,
    example_prompts,
    model: str,
    num_logprobs: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare BF16 baseline logprobs against online per-channel-quantized
    model.

    Runs the same model twice -- once in BF16 (baseline) and once with online
    FP8 per-channel quantization -- then checks that the top log-probabilities
    are close.  Only 4 tokens are generated to keep the test fast while still
    catching numerical divergence beyond expected per-channel error.
    """
    with monkeypatch.context() as m:
        m.setenv("TOKENIZERS_PARALLELISM", "true")

        baseline_outputs = quant_baseline_logprobs(
            model,
            example_prompts,
            max_model_len=MAX_MODEL_LEN,
            max_tokens=MAX_TOKENS,
            num_logprobs=num_logprobs,
        )

        with vllm_runner(
            model,
            max_model_len=MAX_MODEL_LEN,
            enforce_eager=True,
            quantization="fp8_per_channel",
        ) as vllm_model:
            test_outputs = vllm_model.generate_greedy_logprobs(
                example_prompts, MAX_TOKENS, num_logprobs
            )

        check_logprobs_close(
            outputs_0_lst=baseline_outputs,
            outputs_1_lst=test_outputs,
            name_0="bf16",
            name_1="fp8_per_channel",
        )
