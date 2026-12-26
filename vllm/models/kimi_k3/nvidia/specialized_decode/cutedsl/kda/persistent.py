# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent pipelined scan for the deferred RecoverSSM verify (KdaSplitPS).

KdaSplitWSGlobal's prep kernel (the same operand blocks, written straight to global
memory) followed by a persistent scan instead of one scan CTA per item:

- one CTA per SM walks the items c, c + ctas, ... (strided, as KdaFusedWS);
- a producer warp streams the items' state pages (bulk copies, a `PAGES`-deep
  ring) and, once the prep grid has completed, their operand blocks (a
  `BLOCKS`-deep ring). The first pages are requested before the grid dependency
  wait (the checkpoint does not depend on the prep). Before it refills a page
  slot it bulk-stores the checkpoint the scan group left there;
- the scan group (8 warps, thread (g, l): rows g + 32 r, keys 4 (l + 8 c) +
  [0, 4), as KdaSplitWS) takes a page into registers, replays it, writes the
  checkpoint back into the page slot and forms the 2q row dot products of up to
  four rows per key chunk (each operand load feeds four rows instead of two);
- a tail warpgroup (thread = channel) runs item j's q x q solve, gated RMSNorm,
  corrections and outputs while the scan group works on item j + 1 (the dots
  are double-buffered and handed over by mbarrier);
- with QUANT_OUT, the tail stages the BF16 outputs in shared memory and producer
  warps 1-3 write their MXFP8 codes and scales (see outquant).

Every per-row and per-channel operation is KdaSplitWS's (the same instructions in
the same order per value): outputs, checkpoints, corrections and records are
bitwise equal to KdaSplitWS / KdaFusedWS."""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32

from ..common.primitives import (
    add_rn,
    alloc,
    at,
    bits_float,
    copy_g2s,
    float_bits,
    fma,
    fma2,
    launch,
    prefetch_bytes,
    wait,
    warp_sum,
    zeros,
)
from .fused import a_index, b_index
from .fused_ws import COPY_BYTES, PAGE_BYTES, K, load_shared_f32x4
from .kernel import reciprocal, sqrt_approx, triton_sigmoid
from .outquant import (
    bf16x2_e4m3x2,
    mx_scale,
    padded_cols,
    scale_index,
    store_global_u32x2,
)
from .specialized import (
    fence_async_shared,
    set_max_registers,
    store_bulk,
    sync_threads,
    wait_bulk_reads,
)
from .split_ws import (
    CHUNKS,
    GROUP_THREADS,
    LANES,
    PREP_THREADS,
    QUANT_ARG,
    ROWS,
    KdaSplitWS,
    store_shared_f32x4,
    wait_bulk_all,
)

PRODUCER_THREADS = 128  # one warpgroup (setmaxnreg is per warpgroup); warp 0 works
TAIL_THREADS = 128  # one warpgroup, thread = channel
PS_THREADS = PRODUCER_THREADS + GROUP_THREADS
THREADS = PS_THREADS + TAIL_THREADS
PRODUCER_REGISTERS, TAIL_REGISTERS = 40, 56
SCAN_REGISTERS = (  # 208: the rest of the 64K registers
    (65536 - PRODUCER_THREADS * PRODUCER_REGISTERS - TAIL_THREADS * TAIL_REGISTERS)
    // GROUP_THREADS
    // 8
    * 8
)
TAIL_BARRIER = 4  # named barrier of the tail warpgroup
OQ_THREADS = 96  # producer warps 1-3: the output quant (QUANT_OUT)


def dot_rows(tokens):
    """Rows per pass of the dot products: all four while the accumulators fit."""
    return 4 if 2 * tokens <= 12 else 2


class KdaSplitPS(KdaSplitWS):
    """KdaSplitWS's operands and workspace with KdaSplitWSGlobal's prep (operand
    blocks straight to global memory, six prep CTAs per SM, the second F_B half
    loaded late: the prep is latency-bound at DEP item counts, where occupancy
    decides it); the scan on persistent CTAs (one per SM at most)."""

    GLOBAL_BLOCK, PREP_MIN_BLOCKS, EARLY_FB2 = True, 6, False
    DOT_TILE = 0
    # Ring depths: the tail warpgroup holds item j's operand block while the scan
    # group works on item j + 1, so the block ring is one slot deeper.
    PAGES, BLOCKS = 2, 3
    # The producer also prefetches into L2 the state page of the item PF_AHEAD past
    # the one it loads: with two page slots an SM has about one page in flight,
    # which caps the scan's state bandwidth. A hint only.
    PF_AHEAD = 1
    # Prep latency (see KdaSplitWS; CPF is set per device in __init__).
    SMEM_DECAYS = PREP_BULK = NORMD = FBFRAG = A_EXP_AFTER_WAIT = True
    FAS_PAD = 16
    # The CTAs walk the items of the real requests only: a padded row takes no turn
    # in the rounds (its outputs are the prep's zeros).
    PACK = False

    def __init__(
        self, heads, tokens, gate_mode, has_bias, conv_dim_first, window, items, rq,
        sms,
    ):  # fmt: skip
        super().__init__(
            heads, tokens, gate_mode, has_bias, conv_dim_first, window, items, rq
        )
        # As few CTAs as give each the same item count (ceil(items / sms) rounds):
        # no last round where a few SMs stream alone while the rest idle. Launch
        # shape only.
        rounds = -(-items // sms)
        self.ctas = min(sms, -(-items // rounds))
        self.sms = sms
        # The prep's conv / record prefetch distance: its first wave of CTAs.
        self.CPF = self.PREP_MIN_BLOCKS * sms

    def grid(self):
        # The number of real items is known on the device only: every SM takes part.
        return min(self.sms, self.items) if self.PACK else self.ctas

    @cute.jit
    def __call__(self, *args):
        launch(
            self.prep_kernel,
            args,
            self.items,
            PREP_THREADS,
            min_blocks_per_mp=self.PREP_MIN_BLOCKS,
        )
        launch(self.pscan_kernel, args, self.grid(), THREADS, min_blocks_per_mp=1)

    @cute.jit
    def pack_requests(self, args, order, count, tid):
        """Warp 0: the real requests in order (`order`) and their number."""
        requests: cutlass.Constexpr = args[10].shape[0] // self.tokens
        words: cutlass.Constexpr = -(-requests // 32)
        real = cute.make_rmem_tensor(words, Int32)
        before = Int32(0)
        for w in cutlass.range_constexpr(words):
            request = 32 * w + tid
            real[w] = Int32(0)
            if request < requests:
                real[w] = Int32(Int32(args[8][request, 0]) > 0)
        for w in cutlass.range_constexpr(words):
            position, total = real[w], real[w]  # inclusive prefix sum over the lanes
            for k in cutlass.range_constexpr(5):
                other = cute.arch.shuffle_sync_bfly(total, 1 << k)
                if tid & (1 << k):
                    position += other
                total += other
            if real[w] != 0:
                order[before + position - 1] = 32 * w + tid
            before += total
        if tid == 0:
            count[0] = before

    @cute.jit
    def locate(self, order, j, first, stride):
        """(head, request) of this CTA's item j."""
        item = first + j * stride
        head, request = item % self.heads, item // self.heads
        if cutlass.const_expr(self.PACK):
            request = order[request]
        return head, request

    @cute.jit
    def page_load(self, args, order, pages, page_full, j, first, stride):
        """Request item j's state page into ring slot j % PAGES (no bytes for a
        padded row)."""
        P: cutlass.Constexpr = self.PAGES
        head, request = self.locate(order, j, first, stride)
        slot = Int32(args[8][request, 0])
        full = page_full + j % P
        if slot > 0:
            cute.arch.mbarrier_arrive_and_expect_tx(full, PAGE_BYTES)
            source = args[9][Int64(slot), None, None, None]
            base = pages.iterator + (j % P) * (K * K)
            for i in cutlass.range_constexpr(PAGE_BYTES // COPY_BYTES):
                rows: cutlass.Constexpr = COPY_BYTES // (K * 4)
                copy_g2s(
                    base + i * rows * K, at(source, head, i * rows, 0), COPY_BYTES, full
                )
        else:
            cute.arch.mbarrier_arrive_and_expect_tx(full, 0)

    @cute.jit
    def page_prefetch(self, args, order, j, first, stride, count):
        """Item j's state page into L2 (no bytes for a padded row)."""
        if j < count:
            head, request = self.locate(order, j, first, stride)
            slot = Int32(args[8][request, 0])
            if slot > 0:
                source = args[9][Int64(slot), None, None, None]
                for i in cutlass.range_constexpr(PAGE_BYTES // COPY_BYTES):
                    rows: cutlass.Constexpr = COPY_BYTES // (K * 4)
                    prefetch_bytes(at(source, head, i * rows, 0), COPY_BYTES)

    @cute.jit
    def block_load(self, args, order, raws, blk_full, j, first, stride):
        Bn: cutlass.Constexpr = self.BLOCKS
        head, request = self.locate(order, j, first, stride)
        item = request * self.heads + head
        full = blk_full + j % Bn
        cute.arch.mbarrier_arrive_and_expect_tx(full, self.block_bytes)
        copy_g2s(at(raws, j % Bn, 0), at(args[22], item, 0), self.block_bytes, full)

    @cute.jit
    def ckpt_store(self, args, order, pages, ckpt, j, first, stride):
        """Item j's checkpoint from its page slot to the state cache (the slot it
        was read from), when the scan wrote one (n > 0); returns once the copy has
        read the slot."""
        P: cutlass.Constexpr = self.PAGES
        head, request = self.locate(order, j, first, stride)
        slot = Int32(args[8][request, 0])
        if ckpt[j % P] != 0 and slot > 0:
            destination = args[9][Int64(slot), None, None, None]
            base = pages.iterator + (j % P) * (K * K)
            for i in cutlass.range_constexpr(PAGE_BYTES // COPY_BYTES):
                rows: cutlass.Constexpr = COPY_BYTES // (K * 4)
                store_bulk(
                    at(destination, head, i * rows, 0), base + i * rows * K, COPY_BYTES
                )
            wait_bulk_reads()

    @cute.kernel
    def pscan_kernel(self, args):
        output = args[10]
        T: cutlass.Constexpr = self.tokens
        H: cutlass.Constexpr = self.heads
        P: cutlass.Constexpr = self.PAGES
        Bn: cutlass.Constexpr = self.BLOCKS
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        requests: cutlass.Constexpr = output.shape[0] // T
        total: cutlass.Constexpr = H * requests
        ctas: cutlass.Constexpr = self.grid()
        first, stride = Int32(cta), Int32(ctas)

        smem = cutlass.utils.SmemAllocator()
        pages = alloc(smem, Float32, (P, K * K), align=1024)
        raws = alloc(smem, Uint8, (Bn, self.block_bytes), align=128)
        dots = alloc(smem, Float32, (2, K, 2 * T + 1))
        out_sums = alloc(smem, Float32, (2, 8, 4))
        bars = alloc(smem, cutlass.Uint64, 2 * P + 2 * Bn + 8, align=8).iterator
        ckpt = alloc(smem, Int32, (P,))  # the page slot holds a checkpoint to store
        order, items = None, Int32(total)
        if cutlass.const_expr(self.PACK):
            order = alloc(smem, Int32, (requests,))
            real = alloc(smem, Int32, (1,))
        oq_s, oq_info = None, None
        if cutlass.const_expr(self.QUANT_OUT):
            # Each item's staged BF16 outputs (two buffers) and (first row, head).
            oq_s = alloc(smem, BFloat16, (2, T, K), align=16)
            oq_info = alloc(smem, Int32, (2, 2))
        page_full, page_empty = bars, bars + P
        blk_full, blk_empty = bars + 2 * P, bars + 2 * P + Bn
        out_full, out_empty = bars + 2 * P + 2 * Bn, bars + 2 * P + 2 * Bn + 2
        dots_full, dots_empty = bars + 2 * P + 2 * Bn + 4, bars + 2 * P + 2 * Bn + 6
        if tid == 0:
            for i in cutlass.range_constexpr(P):
                cute.arch.mbarrier_init(page_full + i, 1)
                cute.arch.mbarrier_init(page_empty + i, GROUP_THREADS)
            for i in cutlass.range_constexpr(Bn):
                cute.arch.mbarrier_init(blk_full + i, 1)
                cute.arch.mbarrier_init(blk_empty + i, TAIL_THREADS)
            for i in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(out_full + i, TAIL_THREADS)
                cute.arch.mbarrier_init(out_empty + i, OQ_THREADS)
                cute.arch.mbarrier_init(dots_full + i, GROUP_THREADS)
                cute.arch.mbarrier_init(dots_empty + i, TAIL_THREADS)
            cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.PACK):  # noqa: SIM102
            if tid < 32:
                self.pack_requests(args, order, real, tid)
        cute.arch.barrier()
        if cutlass.const_expr(self.PACK):
            items = H * real[0]
        count = (items - first + stride - 1) // stride

        if tid < PRODUCER_THREADS:
            set_max_registers(PRODUCER_REGISTERS, increase=False)
            if tid == 0:
                # Pages first: the checkpoints do not depend on the prep grid.
                ahead = Int32(P)
                if count < P:
                    ahead = count
                for j in cutlass.range(ahead, unroll=1):
                    self.page_load(args, order, pages, page_full, j, first, stride)
                for d in cutlass.range_constexpr(self.PF_AHEAD):
                    self.page_prefetch(args, order, P + d, first, stride, count)
                cute.arch.griddepcontrol_wait()
                ahead_b = Int32(Bn)
                if count < Bn:
                    ahead_b = count
                for j in cutlass.range(ahead_b, unroll=1):
                    self.block_load(args, order, raws, blk_full, j, first, stride)
                # Blocks run Bn - P items ahead of the pages (jb >= Bn: every later
                # block is loaded exactly once).
                for j in cutlass.range(P, count, unroll=1):
                    wait(page_empty + j % P, (j // P - 1) % 2, scope="cta")
                    self.ckpt_store(args, order, pages, ckpt, j - P, first, stride)
                    self.page_load(args, order, pages, page_full, j, first, stride)
                    self.page_prefetch(
                        args, order, j + self.PF_AHEAD, first, stride, count
                    )
                    jb = j + (Bn - P)
                    if jb < count:
                        wait(blk_empty + jb % Bn, (jb // Bn - 1) % 2, scope="cta")
                        self.block_load(args, order, raws, blk_full, jb, first, stride)
                cute.arch.griddepcontrol_launch_dependents()
                last = count - P
                if last < 0:
                    last = Int32(0)
                for j in cutlass.range(last, count, unroll=1):
                    wait(page_empty + j % P, (j // P) % 2, scope="cta")
                    self.ckpt_store(args, order, pages, ckpt, j, first, stride)
                wait_bulk_all()
            if cutlass.const_expr(self.QUANT_OUT):  # noqa: SIM102
                if tid >= 32:
                    self.quant_items(
                        args, tid - 32, count, oq_s, oq_info, out_full, out_empty
                    )
        else:
            if tid >= PS_THREADS:
                set_max_registers(TAIL_REGISTERS, increase=False)
                # The tail overwrites the records the prep reads.
                cute.arch.griddepcontrol_wait()
                oq = None
                if cutlass.const_expr(self.QUANT_OUT):
                    oq = (oq_s, oq_info, out_full, out_empty)
                self.tail_items(
                    args, tid - PS_THREADS, count, raws, dots, out_sums, blk_empty,
                    dots_full, dots_empty, oq,
                )  # fmt: skip
            else:
                set_max_registers(SCAN_REGISTERS, increase=True)
                cute.arch.griddepcontrol_wait()
                self.scan_items(
                    args, tid - PRODUCER_THREADS, count, pages, raws, dots,
                    page_full, page_empty, blk_full, ckpt, dots_full, dots_empty,
                )  # fmt: skip

    @cute.jit
    def scan_items(
        self, args, t_g, count, pages, raws, dots_all, page_full, page_empty,
        blk_full, ckpt, dots_full, dots_empty,
    ):  # fmt: skip
        """Per item (scan thread t_g): the page into registers, the replay with the
        checkpoint back into the page slot (handed to the producer), the 2q row dot
        products into the item's dots buffer (handed to the tail warpgroup)."""
        corrections = args[18]
        T: cutlass.Constexpr = self.tokens
        RQ: cutlass.Constexpr = corrections.shape[2]
        P: cutlass.Constexpr = self.PAGES
        Bn: cutlass.Constexpr = self.BLOCKS
        DR: cutlass.Constexpr = dot_rows(T)
        dbuf = dots_all[0, None, None]
        lane_in, base_row = t_g % LANES, t_g // LANES
        for j in cutlass.range(count, unroll=1):
            dbuf = dots_all[j % 2, None, None]
            pslot = j % P
            page = pages.iterator + pslot * (K * K)
            wait(page_full + pslot, (j // P) % 2, scope="cta")
            history = cute.make_rmem_tensor((ROWS, CHUNKS, 4), Float32)
            for r in cutlass.range_constexpr(ROWS):
                for c in cutlass.range_constexpr(CHUNKS):
                    row = base_row + 32 * r
                    values = load_shared_f32x4(
                        page + row * K + 4 * (lane_in + LANES * c)
                    )
                    for e in cutlass.range_constexpr(4):
                        history[r, c, e] = values[e]
            wait(blk_full + j % Bn, (j // Bn) % 2, scope="cta")
            ops = self.block_views(at(raws, j % Bn, 0))
            xv_s, kp_s, dn_s, u_s, v_s, g_s, beta_s, pr_s, meta = ops
            b = 0
            if meta[b, 0] == 0:  # a padded row: no checkpoint
                if t_g == 0:
                    ckpt[pslot] = Int32(0)
                cute.arch.mbarrier_arrive(page_empty + pslot)
            if meta[b, 0] != 0:
                n = meta[b, 4]
                # Replay: S_n = S_0 D_n + sum_t u_t (kn_t P_t), kept when n > 0, as
                # one straight-line body per pending count n.
                for k in cutlass.range_constexpr(RQ + 1):
                    if n == k:
                        self.replay(
                            k, RQ, u_s, kp_s, dn_s, b, base_row, lane_in, history, page
                        )
                # The checkpoint is in the slot: hand it to the producer.
                if t_g == 0:
                    ckpt[pslot] = Int32(n > 0)
                fence_async_shared()
                cute.arch.mbarrier_arrive(page_empty + pslot)
                if cutlass.const_expr(self.DOT_TILE == 3):
                    # Split along output columns. Keep history resident across passes.
                    assert T == 8
                    W: cutlass.Constexpr = T
                    for stripe in cutlass.range_constexpr(2):
                        acc = zeros((4, W, 2), Float32)
                        for c in cutlass.range_constexpr(CHUNKS):
                            key = 4 * (lane_in + LANES * c)
                            for jj in cutlass.range_constexpr(W):
                                x4 = load_shared_f32x4(
                                    at(xv_s, b, 2 * jj + stripe, key)
                                )
                                for rr in cutlass.range_constexpr(4):
                                    r = rr
                                    for pp in cutlass.range_constexpr(2):
                                        pair = fma2(
                                            (
                                                history[r, c, 2 * pp],
                                                history[r, c, 2 * pp + 1],
                                            ),
                                            (x4[2 * pp], x4[2 * pp + 1]),
                                            (acc[rr, jj, 0], acc[rr, jj, 1]),
                                        )
                                        acc[rr, jj, 0], acc[rr, jj, 1] = pair
                        for pair_row in cutlass.range_constexpr(4):
                            red = [Float32(0) for _ in range(8)]
                            for jj in cutlass.range_constexpr(W):
                                red[jj] = acc[pair_row, jj, 0] + acc[pair_row, jj, 1]
                            size = 8
                            for offset in (4, 2, 1):
                                size //= 2
                                upper = (lane_in & offset) != 0
                                for i in cutlass.range_constexpr(size):
                                    send = red[i] if upper else red[i + size]
                                    keep = red[i + size] if upper else red[i]
                                    red[i] = keep + cute.arch.shuffle_sync_bfly(
                                        send, offset
                                    )
                            if cutlass.const_expr(stripe == 0 and pair_row == 0):  # noqa: SIM102
                                if j >= 2:
                                    wait(
                                        dots_empty + j % 2,
                                        (j // 2 - 1) % 2,
                                        scope="cta",
                                    )
                            if lane_in < T:
                                dbuf[base_row + 32 * pair_row, 2 * lane_in + stripe] = (
                                    red[0]
                                )
                else:
                    # The 2q dot products of each row, DR rows per operand load.
                    for half in cutlass.range_constexpr(ROWS // DR):
                        acc = zeros((DR, 2 * T, 2), Float32)
                        for c in cutlass.range_constexpr(CHUNKS):
                            key = 4 * (lane_in + LANES * c)
                            for jj in cutlass.range_constexpr(2 * T):
                                x4 = load_shared_f32x4(at(xv_s, b, jj, key))
                                for rr in cutlass.range_constexpr(DR):
                                    r = DR * half + rr
                                    for pp in cutlass.range_constexpr(2):
                                        pair = fma2(
                                            (
                                                history[r, c, 2 * pp],
                                                history[r, c, 2 * pp + 1],
                                            ),
                                            (x4[2 * pp], x4[2 * pp + 1]),
                                            (acc[rr, jj, 0], acc[rr, jj, 1]),
                                        )
                                        acc[rr, jj, 0], acc[rr, jj, 1] = pair
                        for rr in cutlass.range_constexpr(DR):
                            red = [Float32(0) for _ in range(16)]
                            for jj in cutlass.range_constexpr(2 * T):
                                red[jj] = acc[rr, jj, 0] + acc[rr, jj, 1]
                            selected = Int32(0)
                            size = 16
                            for offset in (4, 2, 1):
                                size //= 2
                                upper = (lane_in & offset) != 0
                                for i in cutlass.range_constexpr(size):
                                    send = red[i] if upper else red[i + size]
                                    keep = red[i + size] if upper else red[i]
                                    red[i] = keep + cute.arch.shuffle_sync_bfly(
                                        send, offset
                                    )
                                if upper:
                                    selected += size
                            row = base_row + 32 * (DR * half + rr)
                            if cutlass.const_expr(half == 0 and rr == 0):  # noqa: SIM102
                                # The tail has read item j - 2 out of this buffer.
                                if j >= 2:
                                    wait(
                                        dots_empty + j % 2,
                                        (j // 2 - 1) % 2,
                                        scope="cta",
                                    )
                            for i in cutlass.range_constexpr(2):
                                if selected + i < 2 * T:
                                    dbuf[row, selected + i] = red[i]
            # The dots (or nothing, for a padded row) to the tail warpgroup, which
            # also releases the block; a padded row writes no dots, so it waits for
            # the buffer here.
            if meta[b, 0] == 0:  # noqa: SIM102
                if j >= 2:
                    wait(dots_empty + j % 2, (j // 2 - 1) % 2, scope="cta")
            cute.arch.mbarrier_arrive(dots_full + j % 2)

    @cute.jit
    def tail_items(
        self, args, p, count, raws, dots_all, out_sums_all, blk_empty, dots_full,
        dots_empty, oq=None,
    ):  # fmt: skip
        """Per item (tail thread p = channel c), once the scan group has handed over
        its 2q row dots: the q x q substitution and the gated RMSNorm with all q
        tokens on one thread (KdaSplitWS's per-value operations in the same order;
        the 32-channel squared sums over the same warp lanes), the corrections and
        the outputs (with `oq`: staged for the output quant); then the dots
        buffer, the staged outputs and the block back."""
        output, corrections, eps = args[10], args[18], args[15]
        T: cutlass.Constexpr = self.tokens
        Bn: cutlass.Constexpr = self.BLOCKS
        c, lane, w = p, p % 32, p // 32
        nw = args[12][c]
        oq_s, oq_info, out_full, out_empty = None, None, None, None
        if cutlass.const_expr(oq is not None):
            oq_s, oq_info, out_full, out_empty = oq
        dots = dots_all[0, None, None]
        out_sums = out_sums_all[0, None, None]
        for j in cutlass.range(count, unroll=1):
            wait(dots_full + j % 2, (j // 2) % 2, scope="cta")
            dots = dots_all[j % 2, None, None]
            out_sums = out_sums_all[j % 2, None, None]
            ops = self.block_views(at(raws, j % Bn, 0))
            xv_s, kp_s, dn_s, u_s, v_s, g_s, beta_s, pr_s, meta = ops
            b = 0
            oq_slot = None
            if cutlass.const_expr(oq is not None):
                # The producer warps have quantized item j - 2 out of this buffer.
                if j >= 2:
                    wait(out_empty + j % 2, (j // 2 - 1) % 2, scope="cta")
                if p == 0:
                    oq_info[j % 2, 0] = Int32(-1)
                    if meta[b, 0] != 0:
                        oq_info[j % 2, 0] = meta[b, 3]
                    oq_info[j % 2, 1] = meta[b, 2]
                oq_slot = oq_s[j % 2, None, None]
            if meta[b, 0] != 0:
                head, token, rec = meta[b, 2], meta[b, 3], meta[b, 5]
                us_new = zeros(T, Float32)
                for t in cutlass.range_constexpr(T):
                    total = dots[c, t]
                    for s in cutlass.range_constexpr(t):
                        total = fma(pr_s[b, a_index(t, s)], us_new[s], total)
                    us_new[t] = (Float32(v_s[b, t, c]) - total) * beta_s[b, t]
                outs = zeros(T, Float32)
                for t in cutlass.range_constexpr(T):
                    o = dots[c, T + t]
                    for s in cutlass.range_constexpr(t + 1):
                        o = fma(pr_s[b, b_index(T, t, s)], us_new[s], o)
                    o = Float32(BFloat16(o))
                    outs[t] = o
                    total = warp_sum(o * o)
                    if lane == 0:
                        out_sums[t, w] = total
                    if rec >= 0:
                        corrections[rec, head, t, c] = us_new[t]
                sync_threads(TAIL_BARRIER, TAIL_THREADS)
                for t in cutlass.range_constexpr(T):
                    sumsq = self.quad_sum(out_sums[t, None])
                    variance = sumsq * (1.0 / 128) + eps
                    rstd = reciprocal(sqrt_approx(variance))
                    sigmoid_gate = triton_sigmoid(Float32(g_s[b, t, c]))
                    result = outs[t] * rstd * nw * sigmoid_gate
                    if cutlass.const_expr(oq is None):
                        output[token + t, head * K + c] = BFloat16(result)
                    else:
                        oq_slot[t, c] = BFloat16(result)
            # Every tail thread is past its reads of the dots and the block.
            cute.arch.mbarrier_arrive(dots_empty + j % 2)
            if cutlass.const_expr(oq is not None):
                cute.arch.mbarrier_arrive(out_full + j % 2)  # outputs staged
            cute.arch.mbarrier_arrive(blk_empty + j % Bn)

    @cute.jit
    def quant_items(self, args, p, count, oq_s, oq_info, out_full, out_empty):
        """The output quant (producer warps 1-3, thread p < 96): per item, once the
        tail has staged its BF16 outputs, eight values per thread (one 16-byte
        shared load), four threads per 32-value block (fmax over the eight
        magnitudes, then xor-shuffles 1 and 2), the block's E8M0 scale and inverse,
        four bf16x2 -> e4m3x2 conversions and one 8-byte code store; thread 4 k
        writes the scale. Then the staging buffer back to the tail."""
        output = args[10]
        codes, scales = args[QUANT_ARG], args[QUANT_ARG + 1]
        T: cutlass.Constexpr = self.tokens
        PASSES: cutlass.Constexpr = -(-(T * K) // (8 * OQ_THREADS))
        cols: cutlass.Constexpr = padded_cols(output.shape[1])
        for j in cutlass.range(count, unroll=1):
            wait(out_full + j % 2, (j // 2) % 2, scope="cta")
            row0, head = oq_info[j % 2, 0], oq_info[j % 2, 1]
            if row0 >= 0:
                for k in cutlass.range_constexpr(PASSES):
                    unit = p + OQ_THREADS * k  # 8-value unit: token unit // 16
                    t, c0 = unit // 16, 8 * (unit % 16)
                    valid = unit < T * 16
                    # Every lane runs the block shuffles (full mask): past the last
                    # unit a lane reads token 0 and stores nothing.
                    if unit >= T * 16:
                        t = Int32(0)
                    words = load_shared_f32x4(at(oq_s, j % 2, t, c0))
                    amax = Float32(0)
                    for i in cutlass.range_constexpr(4):
                        w = Uint32(float_bits(words[i]))
                        lo = bits_float(w << 16)
                        hi = bits_float(w & 0xFFFF0000)
                        amax = cute.arch.fmax(amax, abs(lo))
                        amax = cute.arch.fmax(amax, abs(hi))
                    amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, 1))
                    amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, 2))
                    e, inv = mx_scale(amax)
                    pair = [bf16x2_e4m3x2(float_bits(words[i]), inv) for i in range(4)]
                    lo_word = (pair[0] & 0xFFFF) | (pair[1] << 16)
                    hi_word = (pair[2] & 0xFFFF) | (pair[3] << 16)
                    if valid:
                        store_global_u32x2(
                            at(codes, row0 + t, head * K + c0), lo_word, hi_word
                        )
                    if valid:  # noqa: SIM102
                        if unit % 4 == 0:
                            idx = scale_index(row0 + t, head * 4 + c0 // 32, cols)
                            scales[idx] = Uint8(e)
            cute.arch.mbarrier_arrive(out_empty + j % 2)

    @cute.jit
    def replay(
        self, k: cutlass.Constexpr, RQ: cutlass.Constexpr, u_s, kp_s, dn_s, b,
        base_row, lane_in, history, page,
    ):  # fmt: skip
        """The replay of an item with exactly k pending tokens: u and kn P for t < k,
        KdaSplitWS's FMA pairs per term, then one + 0.0 for the RQ - k skipped terms
        (the prep zeroes u and kn P past n, so each adds (+0) x (+0): bitwise), the
        decay FMA and, when k > 0, the checkpoint into the page slot."""
        u = cute.make_rmem_tensor((ROWS, max(k, 1)), Float32)
        for r in cutlass.range_constexpr(ROWS):
            for t in cutlass.range_constexpr(k):
                u[r, t] = u_s[b, t, base_row + 32 * r]
        for c in cutlass.range_constexpr(CHUNKS):
            key = 4 * (lane_in + LANES * c)
            d4 = load_shared_f32x4(at(dn_s, b, key))
            final = zeros((ROWS, 4), Float32)
            for t in cutlass.range_constexpr(k):
                self.replay_term(u, kp_s, b, t, key, final)
            if cutlass.const_expr(k < RQ):
                for r in cutlass.range_constexpr(ROWS):
                    for e in cutlass.range_constexpr(4):
                        # inline PTX: no nsz fold of x + 0.0
                        final[r, e] = add_rn(final[r, e], Float32(0.0))
            for r in cutlass.range_constexpr(ROWS):
                for pp in cutlass.range_constexpr(2):
                    pair = fma2(
                        (history[r, c, 2 * pp], history[r, c, 2 * pp + 1]),
                        (d4[2 * pp], d4[2 * pp + 1]),
                        (final[r, 2 * pp], final[r, 2 * pp + 1]),
                    )
                    history[r, c, 2 * pp], history[r, c, 2 * pp + 1] = pair
                if cutlass.const_expr(k > 0):
                    store_shared_f32x4(
                        page + (base_row + 32 * r) * K + key,
                        [history[r, c, e] for e in range(4)],
                    )

    @cute.jit
    def replay_term(self, u, kp_s, b, t, key, final):
        """final[r, :] += u[r, t] * kn_t P_t[key : key + 4] (KdaSplitWS's FMA pairs)."""
        k4 = load_shared_f32x4(at(kp_s, b, t, key))
        for r in cutlass.range_constexpr(ROWS):
            for pp in cutlass.range_constexpr(2):
                pair = fma2(
                    (u[r, t], u[r, t]),
                    (k4[2 * pp], k4[2 * pp + 1]),
                    (final[r, 2 * pp], final[r, 2 * pp + 1]),
                )
                final[r, 2 * pp], final[r, 2 * pp + 1] = pair
