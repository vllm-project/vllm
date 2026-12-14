# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache

import torch

import vllm._custom_ops as ops
import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.utils.flashinfer import flashinfer_scaled_fp8_mm
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

from .base import Fp8LinearLayerConfig
from .flashinfer import FlashInferFp8LinearKernel

# Largest token count run on the skinny kernel. Up to 32 tokens it is still
# faster alone when K <= 2048, but serving with 17 to 32 tokens per step was
# slower end to end than with FlashInfer.
MAX_SKINNY_TOKENS = 16


@cache
def _max_skinny_tokens(n: int, k: int, sm121: bool) -> int:
    # Against autotuned bmm_fp8 on SM120: above 48 MiB of weight bmm_fp8 is
    # at DRAM bandwidth from 4 tokens on when N >= K (e.g. 28672x4096) and
    # from about 16 when K > N (e.g. 4096x14336); 6144x4096 is level at 10.
    if n * k > 48 * 2**20:
        tokens = 12 if k > n else 2
    elif k >= 4096 and n * k > 16 * 2**20:
        tokens = 8
    else:
        tokens = MAX_SKINNY_TOKENS
    # On SM121 (GB10) FlashInfer catches up sooner when K is large: with
    # K = 14336 it is level at 8 tokens and ~5% faster at 12 to 16.
    if k > 8192 and sm121:
        tokens = min(tokens, 8)
    return tokens


class SkinnyFp8LinearKernel(FlashInferFp8LinearKernel):
    """Per-tensor FP8 linear for SM12x: small batches run on a skinny
    tensor-core GEMM, larger ones on FlashInfer's FP8 GEMM. Both take the same
    FP8 activation and weight."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_device_capability_family(120):
            return False, "requires an SM12x device."
        if not hasattr(torch.ops._C, "fp8_skinny_mm"):
            return False, "fp8_skinny_mm is not built."
        if envs.VLLM_BATCH_INVARIANT:
            return False, "not batch invariant."
        return super().is_supported(compute_capability)

    @classmethod
    def can_implement(cls, c: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        if (c.out_dtype or c.input_dtype) != torch.bfloat16:
            return False, "requires bfloat16 output."
        n, k = c.weight_shape
        if n % 8 or k % 64:
            return False, "requires N % 8 == 0 and K % 64 == 0."
        return super().can_implement(c)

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
        # can_implement admits only bfloat16 output; both paths return it.
        assert out_dtype == torch.bfloat16
        return _skinny_fp8_mm_op(A, B, As, Bs, bias)


def _skinny_fp8_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    # b is the [K, N] view of the [N, K] checkpoint weight.
    sm121 = current_platform.is_device_capability(121)
    if a.shape[0] <= _max_skinny_tokens(b.shape[1], b.shape[0], sm121):
        return ops.fp8_skinny_mm(a, b.t(), a_scale, b_scale, bias)
    return flashinfer_scaled_fp8_mm(
        a, b, out_dtype=torch.bfloat16, scale_a=a_scale, scale_b=b_scale, bias=bias
    )


def _skinny_fp8_mm_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return a.new_empty(a.shape[0], b.shape[1], dtype=torch.bfloat16)


direct_register_custom_op(
    "skinny_fp8_mm", _skinny_fp8_mm, fake_impl=_skinny_fp8_mm_fake
)
_skinny_fp8_mm_op = eager_bypass_custom_op("skinny_fp8_mm", _skinny_fp8_mm)
