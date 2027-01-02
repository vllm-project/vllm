# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Qwen3.5 sequence parallelism (`VLLM_RESIDUAL_SP_MIN_TOKENS`)."""

import json

import pytest

from tests.models.registry import _HfExamplesInfo
from tests.utils import compare_all_settings, multi_gpu_test
from vllm.platforms import current_platform

MODEL_ID = "vllm/Qwen3.5-0.8B-text-only"
MOE_MODEL_ID = "vllm/Qwen3.5-35B-A3B-text-only"
MOE_HF_OVERRIDES = {
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "num_experts": 16,
    "num_experts_per_tok": 4,
}


@pytest.mark.skipif(not current_platform.is_xpu(), reason="Qwen3.5 SP is XPU-only.")
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize(
    "model_id, hf_overrides",
    [(MODEL_ID, {}), (MOE_MODEL_ID, MOE_HF_OVERRIDES)],
    ids=["dense", "moe"],
)
def test_sp_matches_tp_generation(model_id: str, hf_overrides: dict):
    """TP+SP matches TP. Chunked prefill splits the prompt into a chunk long
    enough for the fused AG+GEMM and a shorter, odd-length one that is not."""
    _compare_sp_with_tp(model_id, hf_overrides, ["--tensor-parallel-size", "2"])


@pytest.mark.skipif(not current_platform.is_xpu(), reason="Qwen3.5 SP is XPU-only.")
@multi_gpu_test(num_gpus=4)
def test_sp_matches_tp_generation_dp_ep_moe():
    """With DP+EP sequence-parallel MoE the layers always get a token shard;
    without residual SP they gather it and run the plain TP path."""
    _compare_sp_with_tp(
        MOE_MODEL_ID,
        MOE_HF_OVERRIDES,
        [
            "--tensor-parallel-size",
            "2",
            "--data-parallel-size",
            "2",
            "--enable-expert-parallel",
        ],
        # Greedy tokens from dummy weights hide a missing all-reduce.
        method="generate_close",
    )


def _compare_sp_with_tp(
    model_id: str, hf_overrides: dict, parallel_args: list, method: str = "generate"
):
    model_info = _HfExamplesInfo(model_id)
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
        "--gpu-memory-utilization",
        "0.5",
        *parallel_args,
        "--distributed-executor-backend",
        "mp",
        *(["--hf-overrides", json.dumps(hf_overrides)] if hf_overrides else []),
    ]
    compare_all_settings(
        model_id,
        [args, args],
        [
            {"VLLM_RESIDUAL_SP_MIN_TOKENS": "0"},
            {"VLLM_RESIDUAL_SP_MIN_TOKENS": "1"},
        ],
        method=method,
        prompt="Summarize: " + "The quick brown fox jumps over the lazy dog. " * 260,
    )
