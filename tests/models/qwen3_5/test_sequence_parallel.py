# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for dense Qwen3.5 sequence parallelism (`VLLM_RESIDUAL_SP_MIN_TOKENS`)."""

import pytest

from tests.models.registry import _HfExamplesInfo
from tests.models.utils import check_logprobs_close
from tests.utils import create_new_process_for_each_test
from vllm.platforms import current_platform

MODEL_ID = "vllm-project/Qwen3.5-0.8B-text-only"


def _count_fused_all_gathers(model) -> None:
    """Count this worker's fused AG+GEMM calls from here on."""
    from vllm.models.qwen3_5.xpu.ops.ag_gemm import BF16AgGemm

    should_run = BF16AgGemm.should_run
    model.fused_all_gathers = 0

    def counted(self, x, linear):
        fused = should_run(self, x, linear)
        model.fused_all_gathers += fused
        return fused

    BF16AgGemm.should_run = counted  # type: ignore[method-assign]


def _fused_all_gathers(model) -> int:
    return model.fused_all_gathers


@pytest.mark.skipif(
    not (current_platform.is_cuda() or current_platform.is_xpu()),
    reason="Dense Qwen3.5 SP requires CUDA or XPU.",
)
@create_new_process_for_each_test()
def test_tp_sp_generation(vllm_runner, monkeypatch, num_gpus_available, enable_pickle):
    """SP generation matches the plain TP baseline on an odd-length prefill,
    long enough for the fused AG+GEMM, and on decode steps."""
    if num_gpus_available < 2:
        pytest.skip("Need at least 2 GPUs")
    model_info = _HfExamplesInfo(MODEL_ID)
    model_info.check_transformers_version(on_fail="skip")
    model_info.check_available_online(on_fail="skip")

    prompts = [
        "Hello, my name is Alice",
        "Summarize: " + "The quick brown fox jumps over the lazy dog. " * 260,
    ]
    outputs = []
    for min_tokens in ("0", "1"):
        monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", min_tokens)
        with vllm_runner(
            MODEL_ID,
            dtype="bfloat16",
            max_model_len=4096,
            max_num_batched_tokens=4096,
            max_num_seqs=8,
            enforce_eager=True,
            tensor_parallel_size=2,
            distributed_executor_backend="mp",
        ) as llm:
            if current_platform.is_cuda():
                enabled = llm.apply_model(
                    lambda model: model.model.use_residual_sequence_parallel
                )
                assert enabled == [min_tokens == "1"] * 2
            check_xpu_fusion = min_tokens == "1" and current_platform.is_xpu()
            if check_xpu_fusion:
                llm.apply_model(_count_fused_all_gathers)
            outputs.append(
                llm.generate_greedy_logprobs(prompts, max_tokens=8, num_logprobs=5)
            )
            if check_xpu_fusion:
                # SP and TP can round alike, so check the fused path ran.
                fused_calls = llm.apply_model(_fused_all_gathers)
                assert all(calls > 0 for calls in fused_calls), fused_calls
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="tp",
        name_1="tp+sp",
    )
