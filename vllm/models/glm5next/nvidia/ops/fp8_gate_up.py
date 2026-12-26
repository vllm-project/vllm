# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 block-FP8 dense gate/up projection and clamped SwiGLU."""

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.config.compilation import CompilationMode
from vllm.model_executor.kernels.linear.fp8.deep_gemm import (
    DeepGemmFp8BlockLinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.flashinfer import (
    FlashInferFp8DeepGemmDynamicBlockLinearKernel,
)
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.platforms import current_platform


def fused_gate_up_min_tokens(
    proj: MergedColumnParallelLinear, limit: float | None, round_silu: bool
) -> int | None:
    """Select a minimum batch using the post-TP width and linear backend."""
    config = get_current_vllm_config()
    compilation = config.compilation_config
    # Eager PyTorch also rounds sigmoid. Leave that path alone.
    if not round_silu and (
        compilation.mode == CompilationMode.NONE or compilation.backend == "eager"
    ):
        return None
    method = proj.quant_method
    if not (
        limit == 10.0
        and current_platform.is_cuda()
        and current_platform.is_device_capability(90)
        and hasattr(torch.ops._C, "sm90_fp8_gate_up")
        and not envs.VLLM_BATCH_INVARIANT
        and isinstance(method, Fp8LinearMethod)
        and method.weight_block_size == [128, 128]
        and method.out_dtype == torch.bfloat16
        and isinstance(
            method.fp8_linear,
            (
                DeepGemmFp8BlockLinearKernel,
                FlashInferFp8DeepGemmDynamicBlockLinearKernel,
            ),
        )
        and proj.input_size_per_partition == 4096
        and config.lora_config is None
    ):
        return None

    # Each CTA computes 128 rows and 128 output columns. Require at least
    # 384 full tiles of work on H200 to avoid slow, narrow prefill shapes.
    width = proj.output_size_per_partition // 2
    # The standalone CUDA activation is a stronger baseline than Inductor.
    # At width 1536 the fused path still loses to CUDA at 6144 tokens.
    if width == 1536:
        return 8192 if round_silu else 4096
    return {12288: 512, 6144: 1024, 3072: 2048}.get(width)


def fused_gate_up(
    x: torch.Tensor, proj: MergedColumnParallelLinear, round_silu: bool
) -> torch.Tensor:
    """Return the BF16 input to down_proj without materializing Gate and Up."""
    xq, sx = per_token_group_quant_fp8(
        x, group_size=128, column_major_scales=True, tma_aligned_scales=True
    )
    out = x.new_empty((x.shape[0], proj.output_size_per_partition // 2))
    torch.ops._C.sm90_fp8_gate_up(
        out, xq, proj.weight, sx, proj.weight_scale_inv, round_silu
    )
    return out
