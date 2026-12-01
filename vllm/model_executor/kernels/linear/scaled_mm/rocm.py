# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import direct_register_custom_op

from .ScaledMMLinearKernel import (
    FP8ScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
)

_RDNA4_AITER_FP8_FULL_SHAPES = frozenset({(24576, 4096)})
_RDNA4_AITER_FP8_MID_M_SHAPES = frozenset({(12288, 4096), (10240, 4096), (4096, 12288)})


def _use_rdna4_aiter_triton_fp8(M: int, N: int, K: int, out_dtype: torch.dtype) -> bool:
    if out_dtype is not torch.bfloat16:
        return False
    from vllm._aiter_ops import rocm_aiter_ops

    if not rocm_aiter_ops.is_rdna_linear_enabled():
        return False
    if (N, K) in _RDNA4_AITER_FP8_FULL_SHAPES and M <= 1024:
        return True
    return (N, K) in _RDNA4_AITER_FP8_MID_M_SHAPES and 128 <= M <= 512


def rocm_per_tensor_float_w8a8_scaled_mm_impl(
    A: torch.Tensor,
    B: torch.Tensor,
    out_dtype: torch.dtype,
    As: torch.Tensor,
    Bs: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    M = A.shape[0]
    K, N = B.shape[0], B.shape[1]
    if _use_rdna4_aiter_triton_fp8(M, N, K, out_dtype):
        from aiter.ops.triton.gemm.basic.gemm_a8w8 import gemm_a8w8

        x_scale = As.reshape(1).float().expand(M).contiguous()
        w_scale = Bs.reshape(1).float().expand(N).contiguous()
        return gemm_a8w8(
            A,
            B.t(),
            x_scale,
            w_scale,
            bias=bias,
            dtype=out_dtype,
        )
    if (
        M <= 4
        and K % 16 == 0
        and N % 16 == 0
        and ((bias is None) or (bias.dtype == out_dtype))
    ):
        output = ops.wvSplitKQ(
            B.t(),
            A,
            out_dtype,
            As,
            Bs,
            num_compute_units(),
            bias,
        )
    # Fallback
    else:
        output = torch._scaled_mm(
            A,
            B,
            out_dtype=out_dtype,
            scale_a=As,
            scale_b=Bs,
            bias=bias,
        )
    return output


def rocm_per_tensor_float_w8a8_scaled_mm_fake(
    A: torch.Tensor,
    B: torch.Tensor,
    out_dtype: torch.dtype,
    As: torch.Tensor,
    Bs: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    return A.new_empty((*A.shape[:-1], B.shape[1]), dtype=out_dtype)


if current_platform.is_rocm():
    direct_register_custom_op(
        op_name="rocm_per_tensor_float_w8a8_scaled_mm_impl",
        op_func=rocm_per_tensor_float_w8a8_scaled_mm_impl,
        fake_impl=rocm_per_tensor_float_w8a8_scaled_mm_fake,
    )


class ROCmFP8ScaledMMLinearKernel(FP8ScaledMMLinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "requires ROCm."

        from vllm.platforms.rocm import (
            get_cdna_version,
            on_gfx12x,
            on_gfx117x,
            on_gfx1250,
        )

        # wvSplitKQ (skinny GEMM) is excluded from the gfx1250 build.
        if on_gfx1250():
            return False, "wvSplitKQ (skinny GEMM) is not built on gfx1250"

        # Restore RDNA4 (gfx12x) dropped by the get_cdna_version()>2 refactor.
        if get_cdna_version() <= 2 and not (on_gfx12x() or on_gfx117x()):
            return (
                False,
                "requires CDNA3+ (gfx942/gfx950), RDNA4 (gfx12x) or gfx1170/gfx1171",
            )

        if not envs.VLLM_ROCM_USE_SKINNY_GEMM:
            return False, "requires VLLM_ROCM_USE_SKINNY_GEMM to be enabled."

        return True, None

    @classmethod
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        per_tensor_activation_scales = (
            c.activation_quant_key.scale.group_shape.is_per_tensor()
        )
        per_tensor_weight_scales = c.weight_quant_key.scale.group_shape.is_per_tensor()

        if not (per_tensor_activation_scales and per_tensor_weight_scales):
            return False, "requires per tensor activation and weight scales."

        return True, None

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        output = torch.ops.vllm.rocm_per_tensor_float_w8a8_scaled_mm_impl(
            A, B, out_dtype, As, Bs, bias
        )
        return torch.narrow(output, 0, 0, A.shape[0]).view(*output_shape)
