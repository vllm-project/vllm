# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP8 activation quantization for the decode MoE FFN, in one pass:
FlashInfer's mxfp8_quantize values with the scales both row-major (what the
routed experts read) and 128x4-swizzled (what FlashInfer's MXFP8 GEMMs read),
as the stock path's fused boundary emits them. It can apply ReLU² first, in
FP32: no fused ReLU² + MXFP8 quantization exists for SM100 in vLLM or
FlashInfer."""

import torch

from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv, round_up

from .allreduce_norm import Mxfp8Input

BLOCK_K = 256
NUM_WARPS = 2


@triton.jit
def _mxfp8_quant_kernel(
    x_ptr,
    q_ptr,
    swizzled_ptr,
    scale_ptr,
    K: tl.constexpr,
    RELU2: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    # [blocks of 32, 32]: each block's amax reduces within a warp.
    blocks = tl.program_id(1) * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
    cols = blocks[:, None] * 32 + tl.arange(0, 32)[None, :]
    valid = blocks < K // 32
    x = tl.load(x_ptr + row * K + cols, valid[:, None], other=0).to(tl.float32)
    if RELU2:
        x = tl.maximum(x, 0.0)
        x = x * x
    # FlashInfer's E8M0 scale: amax / 448 rounded up to a power of two (a
    # subnormal at most half the smallest normal rounds down), and its inverse
    # built from the exponent bits (0 for scale 0 or 254).
    bits = (tl.max(tl.abs(x), axis=1) * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((bits > 0x7FFFFF) | (mantissa > 0x400000))
    scale = tl.minimum((bits >> 23) + round_up.to(tl.int32), 254)
    inv = tl.where(scale == 0, 0, (254 - scale) << 23).to(tl.float32, bitcast=True)
    # Upper bound first, as FlashInfer clamps (a NaN becomes +448).
    q = tl.maximum(tl.minimum(x * inv[:, None], 448.0), -448.0)
    tl.store(q_ptr + row * K + cols, q.to(tl.float8e4nv), valid[:, None])
    scale = scale.to(tl.uint8)
    tl.store(scale_ptr + row * (K // 32) + blocks, scale, valid)
    # 128x4 tiles (512 bytes) of 4 scale columns x 4 row groups of 32 rows.
    tile = (row // 128) * 128 * tl.cdiv(K // 32, 4) * 4 + (blocks // 4) * 512
    swizzled = tile + (row % 32) * 16 + (row % 128 // 32) * 4 + blocks % 4
    tl.store(swizzled_ptr + swizzled, scale, valid)


def uses_shared_mxfp8(ffn) -> bool:
    """Whether both shared-expert projections take MXFP8 input with FlashInfer's
    swizzled scales (`input_scale_layout` None)."""
    shared = getattr(ffn, "shared_expert", None)
    if shared is None:
        return False
    kernels = (
        getattr(p.quant_method, "kernel", None)
        for p in (shared.up_proj, shared.down_proj)
    )
    return all(
        k is not None
        and k.input_quant_key() == kMxfp8Dynamic
        and k.input_scale_layout() is None
        for k in kernels
    )


def mxfp8_quantize(x: torch.Tensor, *, relu2: bool = False) -> Mxfp8Input:
    """Quantize `x` [M, K] (BF16), after ReLU² if `relu2`. The swizzled scales
    are [round_up(M, 128) * round_up(K / 32, 4)], their padding left unset.

    No PDL: beside the routed experts, early-launched CTAs spinning in this
    kernel or its GEMM would take SM time from the routed GEMMs."""
    m, k = x.shape
    assert x.is_contiguous() and k % 32 == 0
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    swizzled = x.new_empty(round_up(m, 128) * round_up(k // 32, 4), dtype=torch.uint8)
    scale = x.new_empty((m, k // 32), dtype=torch.uint8)
    _mxfp8_quant_kernel[(m, cdiv(k, BLOCK_K))](
        x,
        q,
        swizzled,
        scale,
        k,
        relu2,
        BLOCK_K,
        num_warps=NUM_WARPS,
    )
    return Mxfp8Input(q, scale, swizzled)
