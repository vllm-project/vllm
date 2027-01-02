# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Sum weighted BF16 expert outputs across the top-k slots."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm

from ..common import WAVE


@flyc.kernel
def _topk_reduce_impl(
    parts: fx.Tensor,
    ids: fx.Tensor,
    counts: fx.Tensor,
    out: fx.Tensor,
    factors: fx.Tensor,
    H: fx.Constexpr,
    TOP: fx.Constexpr,
    STYLE: fx.Constexpr,
    SORTED: fx.Constexpr,
):
    WIDTH, NT, POLICY, BUFFER, UNIFORM_ROW, CHECK, OOB = STYLE
    E = fx.get_scalar(factors.shape)
    VEC = H // WIDTH
    wave = fx.block_idx.x * (NT // WAVE) + fx.thread_idx.x // WAVE
    row = wave // (VEC // WAVE)
    if fx.const_expr(UNIFORM_ROW):
        row = fx.Int32(
            llvm.call_intrinsic(
                fx.Int32.ir_type, "llvm.amdgcn.readfirstlane", [row.ir_value()], [], []
            )
        )
    col = wave % (VEC // WAVE) * WAVE + fx.thread_idx.x % WAVE
    total = fx.make_rmem_tensor(WIDTH, fx.Float32)
    total.fill(0)
    if fx.const_expr(BUFFER):
        v = fx.rocdl.make_buffer_tensor(parts, max_size=False)
        target = fx.rocdl.make_buffer_tensor(out, max_size=False)
        load = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(POLICY)
            if WIDTH == 8
            else fx.rocdl.BufferCopy64b(POLICY)
            if WIDTH == 4
            else fx.rocdl.BufferCopy32b(POLICY),
            fx.BFloat16,
        )
    else:
        v, target = parts, out
        load = fx.make_copy_atom(fx.UniversalCopy(WIDTH * 16), fx.BFloat16)
    inputs = fx.flat_divide(v, (1, WIDTH))
    outputs = fx.flat_divide(target, (1, WIDTH))
    regs = fx.make_rmem_tensor(WIDTH, fx.BFloat16)

    def accumulate(full):
        for slot in fx.range_constexpr(TOP):
            route = row * TOP + slot
            if fx.const_expr(full):
                pos = ids[route] if SORTED else route
            else:
                index = ids[route]
                if fx.const_expr(SORTED):
                    pos = (index >= 0).select(index, fx.Int32(0))
                    live = index >= 0
                else:
                    pos = route
                    live = (index >= 0) & (index < E)
            if fx.const_expr(OOB and not full):
                # Row -1 lies outside the buffer descriptor and loads as zero.
                pos = live.select(pos, fx.Int32(-1))
            fx.copy(load, fx.slice(inputs, (0, None, pos, col)), regs)
            for j in fx.range_constexpr(WIDTH):
                if fx.const_expr(full or OOB):
                    total[j] = total[j] + regs[j].to(fx.Float32)
                else:
                    total[j] = total[j] + live.select(
                        regs[j].to(fx.Float32), fx.Float32(0)
                    )

    # The GPU scheduler already records the number of live routes.
    # Test it at replay time so invalid slots continue to be masked.
    if row < fx.get_scalar(out.shape[0]):
        if fx.const_expr(CHECK):
            if counts[2] == fx.get_scalar(ids.shape):
                accumulate(True)
            else:
                accumulate(False)
        else:
            accumulate(False)
        for j in fx.range_constexpr(WIDTH):
            regs[j] = total[j].to(fx.BFloat16)
        fx.copy(load, regs, fx.slice(outputs, (0, None, row, col)))


@flyc.jit
def launch_topk_reduce(
    parts,
    ids,
    counts,
    out,
    factors,
    H: fx.Constexpr,
    TOP: fx.Constexpr,
    STYLE: fx.Constexpr,
    SORTED: fx.Constexpr,
    stream: fx.Stream,
):
    WIDTH, NT = STYLE[:2]
    rows = fx.get_scalar(out.shape[0])
    grid = (fx.ceildiv(rows * (H // WIDTH), NT), 1, 1)
    _topk_reduce_impl(parts, ids, counts, out, factors, H, TOP, STYLE, SORTED).launch(
        grid=grid, block=(NT, 1, 1), stream=stream
    )
