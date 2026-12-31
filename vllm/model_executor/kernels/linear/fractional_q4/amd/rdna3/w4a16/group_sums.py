# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm

from ..common import (
    GROUP,
    _at,
    _base,
    _f32,
    _gep,
    _jit_per_device,
    _load,
    _raw,
    _run,
    _stream,
    _vec,
)


@flyc.kernel
def _group_sums(x, sx, k: fx.Constexpr):
    """FP32 sums of BF16 activations over each 256-column group."""
    groups = k // GROUP
    row = fx.Uint32(fx.block_idx.x)
    thread = fx.Uint32(fx.thread_idx.x)
    lane = thread % 32
    wave = thread // 32
    x_row = _gep(_base(x), row * (2 * k) + thread * 16)
    s_row = _gep(_base(sx), (row * groups + wave) * 4)
    for step in fx.range_constexpr(fx.ceildiv(groups, 8).value):
        if step * 8 + wave < groups:
            chunk = _load(_gep(x_row, step * 4096), _vec(8, "bf16"), 2)
            total = fx.Float32(0)
            for i in fx.range_constexpr(8):
                total = total + _f32(_at(chunk, i))
            for shift in fx.range_constexpr(5):
                total = total + fx.gpu.shuffle_xor(total, 1 << shift, 32)
            if lane == 0:
                llvm.store(_raw(total), _gep(s_row, step * 32), alignment=4)


@_jit_per_device
def _launch_group_sums(x, sx, m: fx.Int32, k: fx.Constexpr, stream: fx.Stream):
    _group_sums(x, sx, k).launch(grid=(m, 1, 1), block=(256, 1, 1), stream=stream)


def group_sums(x):
    m, k = x.shape
    sx = torch.empty((m, k // GROUP), dtype=torch.float32, device=x.device)
    args = (m, k, _stream(x))
    _run(_launch_group_sums, (x, sx), args, runtime=1)
    return sx
