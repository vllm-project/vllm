# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Qwen3.5 sequence parallelism (`VLLM_RESIDUAL_SP_MIN_TOKENS`)."""

import json
import os

import pytest
import torch
import torch.multiprocessing as mp

from tests.models.registry import _HfExamplesInfo
from tests.utils import (
    compare_all_settings,
    init_test_distributed_environment,
    multi_gpu_test,
)
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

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


HIDDEN_SIZE = 512
OUTPUT_SIZES = [4096, 4096]
BLOCK_SIZE = 128


def _check_fp8_ag_gemm(
    rank: int,
    tp_size: int,
    distributed_init_port: str,
    strict_quant_scheme: bool,
    online: bool,
) -> None:
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.distributed import get_tp_group
    from vllm.model_executor.kernels.linear.fp8.block_base import FP8BlockParams
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.models.common.ops.sequence_parallel import sp_all_gather
    from vllm.models.common.ops.xpu.ag_gemm import (
        DeepSymmQuantAgGemm,
        TorchSymmFp8BlockAgGemm,
        get_ag_gemm,
    )
    from vllm.utils.import_utils import has_deepsymm

    os.environ["VLLM_STRICT_QUANT_SCHEME"] = str(int(strict_quant_scheme))
    device = torch.device(current_platform.device_type, rank)
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(tp_size, 1, rank, distributed_init_port)

    torch.set_default_dtype(torch.bfloat16)
    vllm_config = VllmConfig(model_config=ModelConfig(dtype="bfloat16"))
    quant_config = (
        OnlineQuantizationConfig(QuantizationConfigArgs(linear="fp8_per_block"))
        if online
        else Fp8Config(weight_block_size=[BLOCK_SIZE, BLOCK_SIZE])
    )
    with set_current_vllm_config(vllm_config), device:
        linear = MergedColumnParallelLinear(
            HIDDEN_SIZE,
            OUTPUT_SIZES,
            bias=False,
            quant_config=quant_config,
            params_dtype=torch.bfloat16,
        )
    # Each rank's shard is a different random block-FP8 weight.
    torch.manual_seed(rank)
    weight = torch.randn(linear.weight.shape, device=device)
    if online:
        # Online layers keep their weights on the meta device until loaded.
        linear.weight = torch.nn.Parameter(weight.bfloat16(), requires_grad=False)
    else:
        linear.weight.data.copy_(weight.to(linear.weight.dtype))
        scale = linear.weight_scale_inv
        scale.data.copy_(0.01 + 0.01 * torch.rand_like(scale, dtype=torch.float32))
    linear.quant_method.process_weights_after_loading(linear)

    ag_gemm = get_ag_gemm(linear)
    expected_cls = (
        DeepSymmQuantAgGemm
        if has_deepsymm() and strict_quant_scheme
        else TorchSymmFp8BlockAgGemm
    )
    assert isinstance(ag_gemm, expected_cls)
    min_fuse_tokens = 128 if isinstance(ag_gemm, DeepSymmQuantAgGemm) else 512
    # Below the fused threshold, above it, and above the in-place `_scaled_mm`
    # threshold, with a ragged token count.
    for tokens_per_rank in (256, 640, 1024):
        x = torch.randn(tokens_per_rank, HIDDEN_SIZE, device=device).bfloat16()
        num_tokens = tokens_per_rank * tp_size - 3
        assert ag_gemm._can_fuse(x, num_tokens) == (tokens_per_rank >= min_fuse_tokens)
        expected, _ = linear(sp_all_gather(x)[:num_tokens])
        if tokens_per_rank == 1024 and isinstance(ag_gemm, TorchSymmFp8BlockAgGemm):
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


@pytest.mark.skipif(
    not current_platform.is_xpu(), reason="Qwen3.5 AG+GEMM is XPU-only."
)
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("strict_quant_scheme", [False, True])
@pytest.mark.parametrize("online", [False, True])
def test_fp8_ag_gemm_matches_linear(strict_quant_scheme: bool, online: bool):
    """The block-FP8 AG+GEMM, fused and unfused, matches the plain linear on
    the gathered input for weight-only (W8A16) and strict W8A8 kernels, with
    checkpoint-quantized and online-quantized weights."""
    mp.spawn(
        _check_fp8_ag_gemm,
        args=(2, str(get_open_port()), strict_quant_scheme, online),
        nprocs=2,
    )


MXFP8_CONFIG = {
    "quant_method": "compressed-tensors",
    "format": "mxfp8-quantized",
    "ignore": [],
    "config_groups": {
        "group_0": {
            "targets": ["Linear"],
            "weights": {
                "num_bits": 8,
                "type": "float",
                "symmetric": True,
                "group_size": 32,
                "strategy": "group",
                "dynamic": False,
                "scale_dtype": "torch.uint8",
            },
            "input_activations": {
                "num_bits": 8,
                "type": "float",
                "symmetric": True,
                "group_size": 32,
                "strategy": "group",
                "dynamic": True,
                "scale_dtype": "torch.uint8",
            },
        }
    },
}


def _check_mxfp8_ag_gemm(
    rank: int, tp_size: int, distributed_init_port: str, mode: str
) -> None:
    from vllm.config import (
        KernelConfig,
        ModelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.distributed import get_tp_group
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsConfig,
    )
    from vllm.model_executor.layers.quantization.inc.inc import INCConfig
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.models.common.ops.sequence_parallel import sp_all_gather
    from vllm.models.common.ops.xpu.ag_gemm import (
        DeepSymmQuantAgGemm,
        TorchSymmMxfp8AgGemm,
        get_ag_gemm,
    )
    from vllm.utils.import_utils import has_deepsymm

    device = torch.device(current_platform.device_type, rank)
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(tp_size, 1, rank, distributed_init_port)

    torch.set_default_dtype(torch.bfloat16)
    if mode == "online":
        quant_config = OnlineQuantizationConfig(QuantizationConfigArgs(linear="mxfp8"))
    elif mode == "inc":
        quant_config = INCConfig(
            weight_bits=8,
            group_size=32,
            data_type="mx_fp",
            packing_format="auto_round:llm_compressor",
            act_bits=8,
        )
    else:
        quant_config = CompressedTensorsConfig.from_config(MXFP8_CONFIG)
    vllm_config = VllmConfig(
        model_config=ModelConfig(dtype="bfloat16"),
        kernel_config=KernelConfig(
            linear_backend="torch" if mode == "torch" else "auto"
        ),
    )
    with set_current_vllm_config(vllm_config), device:
        linear = MergedColumnParallelLinear(
            HIDDEN_SIZE,
            OUTPUT_SIZES,
            bias=True,
            quant_config=quant_config,
            params_dtype=torch.bfloat16,
        )
    # Each rank's shard is a different random MXFP8 weight.
    torch.manual_seed(rank)
    linear.bias.data.normal_()
    weight = torch.randn(linear.weight.shape, device=device).to(linear.weight.dtype)
    if mode == "online":
        # Online layers keep their weights on the meta device until loaded.
        linear.weight = torch.nn.Parameter(weight.bfloat16(), requires_grad=False)
    else:
        linear.weight.data.copy_(weight)
        linear.weight_scale.data.copy_(
            torch.randint(
                120, 126, linear.weight_scale.shape, device=device, dtype=torch.uint8
            )
        )
    linear.quant_method.process_weights_after_loading(linear)

    ag_gemm = get_ag_gemm(linear)
    expected_cls = (
        DeepSymmQuantAgGemm
        if has_deepsymm() and mode != "torch"
        else TorchSymmMxfp8AgGemm
    )
    assert isinstance(ag_gemm, expected_cls)
    # The XPU kernel keeps [N, K]; the Torch kernel stores [K, N].
    n, k = linear.output_size_per_partition, HIDDEN_SIZE
    if isinstance(ag_gemm, TorchSymmMxfp8AgGemm):
        assert ag_gemm._fp8_gemm_layout == (mode != "torch")
    assert tuple(linear.weight.shape) == ((n, k) if mode != "torch" else (k, n))
    # Below the fused threshold and above it, with a ragged token count.
    for tokens_per_rank in (256, 640):
        x = torch.randn(tokens_per_rank, HIDDEN_SIZE, device=device).bfloat16()
        num_tokens = tokens_per_rank * tp_size - 3
        if isinstance(ag_gemm, TorchSymmMxfp8AgGemm):
            assert ag_gemm._can_fuse(x, num_tokens) == (tokens_per_rank >= 512)
        expected, _ = linear(sp_all_gather(x)[:num_tokens])
        actual = ag_gemm(x, num_tokens)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.distributed.barrier(get_tp_group().device_group)


@pytest.mark.skipif(
    not current_platform.is_xpu(), reason="Qwen3.5 AG+GEMM is XPU-only."
)
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("mode", ["xpu", "torch", "online", "inc"])
def test_mxfp8_ag_gemm_matches_linear(mode: str):
    """The MXFP8 AG+GEMM, fused and unfused, matches the plain linear on the
    gathered input for both XPU MXFP8 kernels and online and INC MXFP8
    quantization."""
    mp.spawn(_check_mxfp8_ag_gemm, args=(2, str(get_open_port()), mode), nprocs=2)
