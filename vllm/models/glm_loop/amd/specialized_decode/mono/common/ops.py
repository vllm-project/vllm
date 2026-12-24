# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/mono/device/ops.py
# atom/mono/device/ranks.py
# atom/mono/device/stamps.py
# Shared GLM helpers adapted from ROCm/aiter#6173 at 56d6390def and
# vllm-project/vllm at ca328e297b (Apache-2.0), originally
# aiter/ops/flydsl/kernels/glm5_mono/ops.py:
# Copyright (c) 2025 FlyDSL Project Contributors
# (``global_load`` and ``ld_i32`` from ATOM at 454d0e3023, by way of
# sgl-project/sglang#43984)
"""Device primitives of the mono kernels: wave ops, hardware math, packing and buffer access."""

import flydsl.expr as fx
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from vllm.models.deepseek_v4.amd.mono.common.ops import butterfly, hw_exp2


def wait_vmem():
    """Wait for this wave's vector memory loads and stores (`vmcnt(0)`)."""
    rocdl.s_waitcnt(vmcnt=0)


def wave_max(v):
    return fx.coop.warp_reduce(v, fx.ReductionOp.MAX, width=64)


def global_ptr(addr, words=1):
    """An i32 global pointer with the alignment promised by a word access."""
    return fx.inttoptr(
        fx.Pointer[fx.Int32, fx.AddressSpace.Global, 4 * words].ir_type,
        fx.Int64(addr),
    )


def wave_sum(v):
    return butterfly(v, (32, 16, 8, 4, 2, 1))


def read_lane_i32(value, lane):
    """Lane `lane`'s i32 `value` (v_readlane)."""
    return fx.Int32(rocdl.readlane(T.i32, fx.Int32(value), fx.Int32(lane)))


def bpermute_i32(byte_offset, value):
    """Read an i32 VGPR value from the lane selected by a byte offset."""
    return fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(byte_offset), fx.Int32(value)))


def fp8_roundtrip(lhs, rhs):
    """Round an f32 pair through E4M3FN and return the f32 pair."""
    word = rocdl.cvt_pk_fp8_f32(T.i32, lhs, rhs, fx.Int32(0), False)
    pair_type = fx.Vector.make_type(2, fx.Float32)
    pair = fx.Vector(rocdl.cvt_pk_f32_fp8(res=pair_type, src=word, word_sel=False))
    return pair[0], pair[1]


def fp8_to_bf16x8(word0, word1):
    """Convert two dwords of eight FP8 values to a BF16 vector."""
    one = as_ir_value(fx.Float32(1.0))
    parts = []
    for word in (word0, word1):
        for half in range_constexpr(2):
            pair = fx.Vector(
                rocdl.cvt_scalef32_pk_bf16_fp8(
                    T.vec(2, T.bf16), as_ir_value(word), one, bool(half)
                )
            )
            parts += [pair[0], pair[1]]
    return fx.Vector.from_elements(parts, fx.BFloat16)


def hw_exp(value):
    """e^x as the hardware exp2 of x * log2(e)."""
    return hw_exp2(fx.Float32(value) * 1.4426950408889634)
