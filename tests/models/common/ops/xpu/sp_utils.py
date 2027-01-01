# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared helpers for the XPU sequence-parallel AG+GEMM / GEMM+RS tests."""

import os

import torch

from tests.utils import init_test_distributed_environment
from vllm.platforms import current_platform

HIDDEN_SIZE = 512
OUTPUT_SIZES = [4096, 4096]
ROW_INPUT_SIZE = 4096
BLOCK_SIZE = 128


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


def init_rank(rank: int, tp_size: int, distributed_init_port: str) -> torch.device:
    device = torch.device(current_platform.device_type, rank)
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(tp_size, 1, rank, distributed_init_port)
    torch.set_default_dtype(torch.bfloat16)
    return device


def build_linear(
    device: torch.device,
    rank: int,
    kind: str,
    *,
    row: bool = False,
    strict: bool = True,
):
    """A random-weight linear: column-parallel (AG+GEMM input) or row-parallel
    (GEMM+RS output). `kind` is `bf16`, `fp8` (block FP8), `fp8_online`, or
    `mxfp8_{xpu,torch,online,inc}`; `strict` picks W8A8 over weight-only FP8."""
    from vllm.config import (
        KernelConfig,
        ModelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsConfig,
    )
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.layers.quantization.inc.inc import INCConfig
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

    os.environ["VLLM_STRICT_QUANT_SCHEME"] = str(int(strict))
    quant, _, variant = kind.partition("_")
    online = variant == "online"
    quant_config = {
        "bf16": None,
        "fp8": Fp8Config(weight_block_size=[BLOCK_SIZE, BLOCK_SIZE]),
        "fp8_online": OnlineQuantizationConfig(
            QuantizationConfigArgs(linear="fp8_per_block")
        ),
        "mxfp8_online": OnlineQuantizationConfig(
            QuantizationConfigArgs(linear="mxfp8")
        ),
        "mxfp8_inc": INCConfig(
            weight_bits=8,
            group_size=32,
            data_type="mx_fp",
            packing_format="auto_round:llm_compressor",
            act_bits=8,
        ),
    }.get(kind)
    if kind == "fp8_e8m0":
        from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config

        quant_config = DeepseekV4FP8Config(
            weight_block_size=[BLOCK_SIZE, BLOCK_SIZE], scale_fmt="ue8m0"
        )
    if quant_config is None and quant == "mxfp8":
        quant_config = CompressedTensorsConfig.from_config(MXFP8_CONFIG)
    vllm_config = VllmConfig(
        model_config=ModelConfig(dtype="bfloat16"),
        kernel_config=KernelConfig(
            linear_backend="torch" if kind == "mxfp8_torch" else "auto"
        ),
    )
    with set_current_vllm_config(vllm_config), device:
        if row:
            linear = RowParallelLinear(
                ROW_INPUT_SIZE,
                HIDDEN_SIZE,
                bias=True,
                quant_config=quant_config,
                params_dtype=torch.bfloat16,
            )
        else:
            linear = MergedColumnParallelLinear(
                HIDDEN_SIZE,
                OUTPUT_SIZES,
                bias=True,
                quant_config=quant_config,
                params_dtype=torch.bfloat16,
            )
    # Each rank holds a different random weight shard. The row-parallel bias is
    # replicated across ranks.
    torch.manual_seed(rank)
    bias_seed = 0 if row else rank
    bias = torch.randn(
        linear.bias.shape, generator=torch.Generator().manual_seed(bias_seed)
    )
    linear.bias.data.copy_(bias)
    weight = torch.randn(linear.weight.shape, device=device)
    if quant == "bf16":
        linear.weight.data.copy_(weight * 0.02)
    elif online:
        # Online layers keep their weights on the meta device until loaded.
        linear.weight = torch.nn.Parameter(weight.bfloat16(), requires_grad=False)
    else:
        linear.weight.data.copy_(weight.to(linear.weight.dtype))
        if quant == "fp8":
            scale = linear.weight_scale_inv
            scale.data.copy_(0.01 + 0.01 * torch.rand_like(scale, dtype=torch.float32))
        else:
            linear.weight_scale.data.copy_(
                torch.randint(
                    120,
                    126,
                    linear.weight_scale.shape,
                    device=device,
                    dtype=torch.uint8,
                )
            )
    linear.quant_method.process_weights_after_loading(linear)
    return linear
