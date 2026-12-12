# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for dense Qwen3.5 sequence parallelism (`VLLM_RESIDUAL_SP_MIN_TOKENS`)."""

import pytest

from tests.models.registry import _HfExamplesInfo
from tests.utils import (
    compare_all_settings,
    multi_gpu_test,
)
from vllm.platforms import current_platform

MODEL_ID = "vllm/Qwen3.5-0.8B-text-only"


@pytest.mark.skipif(
    not current_platform.is_xpu(), reason="Dense Qwen3.5 SP is XPU-only."
)
@multi_gpu_test(num_gpus=2)
def test_sp_matches_tp_generation():
    """TP+SP matches TP. Chunked prefill splits the prompt into a chunk long
    enough for the fused AG+GEMM and a shorter, odd-length one that is not."""
    model_info = _HfExamplesInfo(MODEL_ID)
    model_info.check_transformers_version(on_fail="skip")
    model_info.check_available_online(on_fail="skip")

    args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--max-num-batched-tokens",
        "2048",
        "--max-num-seqs",
        "8",
        "--enforce-eager",
        "--tensor-parallel-size",
        "2",
        "--distributed-executor-backend",
        "mp",
    ]
    compare_all_settings(
        MODEL_ID,
        [args, args],
        [
            {"VLLM_RESIDUAL_SP_MIN_TOKENS": "0"},
            {"VLLM_RESIDUAL_SP_MIN_TOKENS": "1"},
        ],
        method="generate",
        prompt="Summarize: " + "The quick brown fox jumps over the lazy dog. " * 260,
    )
