# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for dense Qwen3.5 sequence parallelism (`VLLM_RESIDUAL_SP_MIN_TOKENS`)."""

import pytest
import ray
import torch

from tests.models.registry import _HfExamplesInfo
from tests.utils import (
    compare_all_settings,
    init_test_distributed_environment,
    multi_gpu_test,
    multi_process_parallel,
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


HIDDEN_SIZE = 512
OUTPUT_SIZES = [4096, 4096]
BLOCK_SIZE = 128


def _check_fp8_ag_gemm(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    pp_size: int,
    rank: int,
    distributed_init_port: str,
    *,
    strict_quant_scheme: bool,
) -> None:
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import get_tp_group
    from vllm.model_executor.kernels.linear.fp8.block_base import FP8BlockParams
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.models.common.ops.sequence_parallel import sp_all_gather
    from vllm.models.qwen3_5.xpu.ops.ag_gemm import Fp8BlockAgGemm, get_ag_gemm

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("VLLM_STRICT_QUANT_SCHEME", str(int(strict_quant_scheme)))
    device = torch.device(current_platform.device_type, rank)
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)

    torch.set_default_dtype(torch.bfloat16)
    torch.manual_seed(0)
    vllm_config = VllmConfig(model_config=ModelConfig(dtype="bfloat16"))
    with set_current_vllm_config(vllm_config), device:
        linear = MergedColumnParallelLinear(
            HIDDEN_SIZE,
            OUTPUT_SIZES,
            bias=False,
            quant_config=Fp8Config(weight_block_size=[BLOCK_SIZE, BLOCK_SIZE]),
            params_dtype=torch.bfloat16,
        )
    # Each rank's shard is a different random block-FP8 weight.
    torch.manual_seed(rank)
    linear.weight.data.copy_(
        torch.randn(linear.weight.shape, device=device).to(linear.weight.dtype)
    )
    scale = linear.weight_scale_inv
    scale.data.copy_(0.01 + 0.01 * torch.rand_like(scale, dtype=torch.float32))
    linear.quant_method.process_weights_after_loading(linear)

    ag_gemm = get_ag_gemm(linear)
    assert isinstance(ag_gemm, Fp8BlockAgGemm)
    # Below the fused threshold, above it, and above the in-place `_scaled_mm`
    # threshold, with a ragged token count.
    for tokens_per_rank in (256, 640, 1024):
        x = torch.randn(tokens_per_rank, HIDDEN_SIZE, device=device).bfloat16()
        num_tokens = tokens_per_rank * tp_size - 3
        expected, _ = linear(sp_all_gather(x)[:num_tokens])
        if tokens_per_rank == 1024:
            params = FP8BlockParams.from_layer(linear)
            assert ag_gemm._use_scaled_mm_out(params, tokens_per_rank) == (
                strict_quant_scheme
            )
        actual = ag_gemm(x, num_tokens)
        if strict_quant_scheme:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            torch.testing.assert_close(actual, expected, rtol=2**-7, atol=1e-3)
    torch.distributed.barrier(get_tp_group().device_group)


@ray.remote(num_gpus=1, max_calls=1)
def _fp8_ag_gemm_w8a16_worker(*args) -> None:
    _check_fp8_ag_gemm(*args, strict_quant_scheme=False)


@ray.remote(num_gpus=1, max_calls=1)
def _fp8_ag_gemm_w8a8_worker(*args) -> None:
    _check_fp8_ag_gemm(*args, strict_quant_scheme=True)


@pytest.mark.skipif(
    not current_platform.is_xpu(), reason="Qwen3.5 AG+GEMM is XPU-only."
)
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize(
    "worker", [_fp8_ag_gemm_w8a16_worker, _fp8_ag_gemm_w8a8_worker]
)
def test_fp8_ag_gemm_matches_linear(monkeypatch: pytest.MonkeyPatch, worker):
    """The block-FP8 AG+GEMM, fused and unfused, matches the plain linear on
    the gathered input for weight-only (W8A16) and strict W8A8 kernels."""
    multi_process_parallel(monkeypatch, 2, 1, worker)
