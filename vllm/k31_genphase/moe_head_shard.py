# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 MoE head sharded over the attention-TP group: router logits and routed latent of every row.

The replicated head reads the whole router ``[896, 7168]`` and latent down ``[3584, 7168]`` weights on every rank.
Here rank ``r`` of ``W`` multiplies the rows by its own weight rows only -- router rows ``[r * 896 / W, ...)`` and
latent rows ``[r * 3584 / W, ...)`` -- and the ranks all-gather the results over the MNNVL Lamport workspace.

Bits. An output element depends only on its row of ``x``, its weight row and the order its K products are summed in;
splitting the weight rows over ranks changes none of these. Two launches:

* :func:`run_head_shard_gemm`: the chunked TGV GEMM (``kernels/gemm/chunked_tgv_gemm``) over the latent rows (BF16
  out) and the router rows (FP32 out), each summing K in the replicated head's chunks;
* :class:`MoeHeadGatherKernel`: each rank multicasts its padded GEMM outputs' valid columns into the workspace's
  current Lamport buffer and polls the other ranks' (the family Lamport all-gather's protocol and rotation state),
  writing the gathered ``logits [M, 896]`` FP32 and ``latent [M, 3584]`` BF16 in place; or
  :class:`MoeHeadRouteQuantKernel`: the same all-gather with the MoE prologue's routing and MXFP8 quantization run
  on the polled slices in the same launch (the routed experts' inputs instead of the logits and the latent).

``-0.0`` is the Lamport sentinel's bit pattern: a logit of ``-0.0`` arrives as ``+0.0``, and a latent pair word of
``0x80000000`` (high BF16 ``-0.0`` with low BF16 ``+0.0``) as two ``+0.0``; the values compare equal.
"""

from cutlass import Int32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
@dsl_user_op
def _add_f32_words(a, b, *, loc=None, ip=None):
    """The FP32 sum (round to nearest even) of two FP32 bit patterns, as a bit pattern."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip)],
            "{\n.reg .f32 fa, fb;\nmov.b32 fa, $1;\nmov.b32 fb, $2;\nadd.rn.f32 fa, fa, fb;\nmov.b32 $0, fa;\n}",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_of_f32_words(lo, hi, *, loc=None, ip=None):
    """Two FP32 bit patterns rounded to BF16 (nearest even) and packed, ``lo`` in the low half."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(lo).ir_value(loc=loc, ip=ip), Int32(hi).ir_value(loc=loc, ip=ip)],
            "{\n.reg .f32 fl, fh;\nmov.b32 fl, $1;\nmov.b32 fh, $2;\ncvt.rn.bf16x2.f32 $0, fh, fl;\n}",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )
