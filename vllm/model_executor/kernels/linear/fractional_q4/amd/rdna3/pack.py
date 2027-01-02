# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared RDNA weight preparation for the 32-channel layout."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm

from .common import _base, _gep, _jit_per_device, _load, _raw, _run, _stream, _ty


@flyc.kernel
def _pack(
    qw, ws, off, codes, scales, offsets, groups: fx.Constexpr, centered: fx.Constexpr
):
    # A block transposes a [32 channels, 256 codes] tile.
    block = fx.Uint32(fx.block_idx.x)
    tid = fx.Uint32(fx.thread_idx.x)
    group = block % groups
    channel = (block // groups) * 32 + tid % 32
    src = channel * groups + group
    strip = tid // 32
    for word in fx.range_constexpr(4):
        ptr = _gep(_base(qw), src * 128 + strip * 16 + word * 4)
        bits = fx.Uint32(_load(ptr, _ty("i32"), 1))
        if fx.const_expr(centered):
            # Sign and magnitude of (code - 7.5) for BF16 activations.
            signs = fx.Uint32(0x88888888)
            flips = ((bits ^ signs) & signs) >> 3
            bits = bits ^ signs ^ (flips * 7)
        lo = (bits & 0x0F) | ((bits >> 12) & 0xF0)
        hi = ((bits << 4) & 0x0F00) | ((bits >> 8) & 0xF000)
        lo2 = ((bits << 8) & 0x0F0000) | ((bits >> 4) & 0xF00000)
        hi2 = ((bits << 12) & 0x0F000000) | (bits & fx.Uint32(0xF0000000))
        out = _gep(_base(codes), block * 4096 + tid * 16 + word * 4)
        llvm.store(_raw(lo | hi | lo2 | hi2), out, alignment=4)
    if tid < 32:
        dest = (block * 32 + tid) * 2
        scale = _load(_gep(_base(ws), src * 2), _ty("f16"), 2)
        bias = _load(_gep(_base(off), src * 2), _ty("f16"), 2)
        llvm.store(scale, _gep(_base(scales), dest), alignment=2)
        llvm.store(bias, _gep(_base(offsets), dest), alignment=2)


@_jit_per_device
def _launch_pack(
    qw,
    ws,
    off,
    codes,
    scales,
    offsets,
    n: fx.Constexpr,
    groups: fx.Constexpr,
    centered: fx.Constexpr,
    stream: fx.Stream,
):
    _pack(qw, ws, off, codes, scales, offsets, groups, centered).launch(
        grid=(n // 32 * groups, 1, 1), block=(256, 1, 1), stream=stream
    )


def pack(qw, ws, off, centered=False):
    tensors = tuple(t.contiguous() for t in (qw, ws, off))
    result = [torch.empty_like(t) for t in tensors]
    _run(
        _launch_pack,
        (*tensors, *result),
        (*ws.shape, centered, _stream(qw)),
        dynamic=(),
        runtime=0,
    )
    return result
