# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KdaSplitWF for item counts past its one wave of two CTAs per SM.

Half the threads and no shared state page let four items of six tokens, or three of
eight, share an SM: one wave up to 608 and 456 items on GB300. The state rows go from
L2 to registers, are replayed and stored back, and feed the dot products, 64 rows at a
time. Per item the operations and reduction orders are KdaSplitWF's, so every output,
cache and record is bitwise equal."""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8

from ..common.primitives import alloc, at, launch, warp_sum
from .fused_ws import K
from .kernel import reciprocal, sqrt_approx, triton_sigmoid
from .outquant import emit_mx
from .split_ws import CHUNKS, LANES, PREP_THREADS, ROWS, KdaSplitWF, wait_bulk_all


class KdaSplitOneWave(KdaSplitWF):
    """Operands: KdaSplitWS's without the block workspace, then the MXFP8 output."""

    PRIOR_WARPS = RETAIN_REPLAY = DIRECT_CHECKPOINT = INPLACE_U = QUANT_OUT = True
    INLINE_PRIOR = True
    ROW_GROUP = 16
    SCAN_CTAS = 4

    @cute.jit
    def __call__(self, *args):
        launch(
            self.one_wave_kernel,
            args,
            self.items,
            PREP_THREADS,
            min_blocks_per_mp=self.SCAN_CTAS,
        )

    @cute.kernel
    def one_wave_kernel(self, args):
        conv_type: cutlass.Constexpr = args[3].element_type
        T: cutlass.Constexpr = self.tokens
        p, _, _ = cute.arch.thread_idx()
        item, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        ops = self.block_views(alloc(smem, Uint8, self.block_bytes, align=128).iterator)
        xv_s, kp_s, dn_s, u_s, _, g_s, _, _, _ = ops
        convs = alloc(smem, conv_type, (3, K * self.window))
        xs = alloc(smem, BFloat16, (T, 3, K))
        gs = alloc(smem, BFloat16, (T, K))
        fas = alloc(smem, BFloat16, (T, K + self.FAS_PAD))
        kgs = alloc(smem, BFloat16, (self.rq, 2 * K))
        sums = alloc(smem, Float32, (32, 4))
        psums = alloc(smem, Float32, (64, 4))
        norms = alloc(smem, Float32, 32)
        dots = alloc(smem, Float32, (K, 2 * T + 1))
        bars = alloc(smem, cutlass.Uint64, 2, align=8).iterator
        staging = (convs, xs, gs, fas, sums, psums, kgs, u_s[0, None, None])
        if p == 0:
            cute.arch.mbarrier_init(bars, 1)
            cute.arch.mbarrier_init(bars + 1, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        head, request, slot, rec, n, _ = self.item_info(args, Int32(item))
        page = at(args[9][Int64(slot), None, None, None], head, 0, 0)
        if p == 0:
            self.bulk_stage_pre(
                args, convs, kgs, staging[7], head, slot, rec, bars, bars + 1
            )
        self.prep_item(args, p, Int32(item), staging, ops, None, bars, norms, bars + 1)
        cute.arch.barrier()
        if slot > 0:
            lane = p % LANES
            for half in cutlass.range_constexpr(2):
                row = p // LANES + 64 * half
                history = cute.make_rmem_tensor((ROWS, CHUNKS, 4), Float32)
                self.read_global_history(page, history, row, lane)
                self.replay_page(self.rq, u_s, kp_s, dn_s, row, lane, history, page, n)
                self.striped_dots(history, xv_s, dots, row, lane)
            cute.arch.barrier()
            self.solve_row(args, p, head, rec, dots, ops)
            for t in cutlass.range_constexpr(T):
                total = warp_sum(xv_s[0, t, p] * xv_s[0, t, p])
                if p % 32 == 0:
                    sums[t, p // 32] = total
            cute.arch.barrier()
            nw = args[12][p]
            for t in cutlass.range_constexpr(T):
                variance = self.quad_sum(sums[t, None]) * (1.0 / 128) + args[15]
                rstd = reciprocal(sqrt_approx(variance))
                gate = triton_sigmoid(Float32(g_s[0, t, p]))
                result = xv_s[0, t, p] * rstd * nw * gate
                emit_mx(args, request * T + t, head * K + p, result, False)
        if p == 0:
            wait_bulk_all()
