# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split wide-row deferred RecoverSSM verify (KdaSplitWS): KdaFusedWS's per-item
math (see `fused_ws`, copied verbatim per item) as two kernels instead of one
persistent warp-specialized kernel, for wide steps (many (request, head) items):

- **prep kernel**, one CTA (128 threads, thread c = channel c) per item: the
  convolution, SiLU, norms, F_B gate projection, decays, chunk vectors, replay
  keys and pair products into the item's operand block (layout `block_layout`),
  the conv state update and the key / gate records. The F_B, conv and dt weights,
  the conv window and the old records are loaded before the grid dependency wait;
  only the projected rows wait for the producer of this step.
- **scan kernel**, one CTA (256 threads) per item, two per SM: the item's state
  page by bulk copy (before the grid dependency wait: the page does not depend on
  the prep), then the operand block; the replay and the checkpoint (staged in the
  shared page, one bulk store), the 2q dot products, the q x q substitution, the
  corrections, the gated RMSNorm and the outputs.

Same operands, the same instructions per item and the same reduction orders as
KdaFusedWS: every output (conv state, state checkpoint, outputs, corrections, key
/ gate records) is bitwise equal. With one item in flight per SM KdaFusedWS's
prep and scan phases do not overlap across items; here the many CTAs per SM hide
the per-item latency (B300 serving, TP8, q6, 4 replayed tokens: 24.5 / 30.5 /
32.9 / 43.1 us per layer at R28 / R40 / R48 / R64 vs 30.9 / 41.3 / 42.2 / 56.8
for KdaFusedWS).

The operand blocks live in a global workspace `blocks` [items, block_bytes]
(uint8), passed after the op's own operands (see prepared.executable). Variants:
KdaSplitWS stages each block in shared memory and writes it with one bulk store
(fewer prep CTAs per SM); KdaSplitWSGlobal writes it straight to global memory
(six prep CTAs per SM), faster at 577-900 items on B300."""

import math
from functools import partial

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32

from ..common.primitives import (
    alloc,
    asm,
    at,
    copy_g2s,
    fma,
    fma2,
    launch,
    load_words,
    mma_into,
    prefetch_bytes,
    scatter_reduce,
    view,
    wait,
    zeros,
)
from .fused import a_index, b_index, pair_count
from .fused_ws import COPY_BYTES, META, PAGE_BYTES, K, KdaFusedWS, load_shared_f32x4
from .kernel import mul_rn, reciprocal, sqrt_approx, triton_exp, triton_sigmoid
from .outquant import padded_cols, scale_index
from .specialized import fence_async_shared, load_shared_u32x2, store_bulk, sync_threads
from .wide import load_weight_bf16x4

# One lane's four A-fragment words of one (m-tile, k-chunk) of the gate MMA from the
# fragment-major F_B copy (FBFRAG): 16 contiguous bytes.
load_weight_u32x4 = partial(load_words, count=4, cache_policy="nc", word_type="u32")

# As fused_ws: scan thread (g, l) holds rows g + 32 r, keys 4 (l + 8 c) + [0, 4).
ROWS, LANES, CHUNKS = 4, 8, 4
PREP_THREADS, GROUP_THREADS = 128, 256
SCAN_MIN_BLOCKS = 2
# Kernel operand of the MXFP8 output's codes (QUANT_OUT; the scales at + 1): the
# last two operands, after the operand-block workspace.
QUANT_ARG = -2


@asm()
def store_shared_f32x4(pointer, values):
    return (
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f,~{memory}",
        (pointer, *values),
    )


@asm()
def wait_bulk_all():
    """Every issued bulk store of this thread has completed (written)."""
    return "cp.async.bulk.wait_group 0;", "~{memory}", ()


def block_layout(tokens, rq):
    """(name, byte offset, dtype, shape) of each part of one item's operand block
    (16-byte aligned parts) and the block's size in bytes."""
    p2 = 1 << (pair_count(tokens) - 1).bit_length()
    parts = [
        ("xv", Float32, (1, 2 * tokens, K)),
        ("kp", Float32, (1, rq, K)),
        ("dn", Float32, (1, K)),
        ("u", Float32, (1, rq, K)),
        ("v", Float32, (1, tokens, K)),
        ("g", BFloat16, (1, tokens, K)),
        ("beta", Float32, (1, 8)),
        ("pr", Float32, (1, p2)),
        ("meta", Int32, (1, META)),
    ]
    out, off = [], 0
    for name, dt, shape in parts:
        n = 1
        for d in shape:
            n *= d
        out.append((name, off, dt, shape))
        off += -(-(n * (dt.width // 8)) // 16) * 16
    return out, off


class KdaSplitWS(KdaFusedWS):
    """`items` (request, head) items; `blocks` (operand after the op's own) is the
    operand-block workspace [items, block_bytes] (uint8)."""

    # Shared-memory operand block (bulk-stored), prep CTAs per SM, and whether the
    # second F_B weight half is loaded before the grid dependency wait.
    GLOBAL_BLOCK, PREP_MIN_BLOCKS, EARLY_FB2 = False, 4, True
    # Prep-latency options (KdaSplitPS sets them; the same values reach the same
    # registers and shared rows, only load forms and issue order change):
    # - SMEM_DECAYS: with GLOBAL_BLOCK, the gate decays cross threads through
    #   shared memory instead of a global write and read-back of the block.
    # - FAS_PAD: f_a staging row padding (BF16 elements). 256-byte rows put the
    #   gate MMA's B-fragment loads of all token rows on the same banks; 16 more
    #   elements make them conflict-free.
    # - PREP_BULK (dim-first conv state only): the staging (conv window, old
    #   records, projected rows) by bulk copies on one mbarrier, the window and
    #   records from thread 0 before the grid dependency wait and the 5 T
    #   projected rows from 5 T lanes of warp 0 after it, instead of per-thread
    #   16-byte cp.async.
    # - CPF (with PREP_BULK): thread 0 also prefetches into L2 the conv window and
    #   old records of item + CPF, an item of a later wave.
    # - NORMD (with PREP_BULK): each norm factor computed once (thread p, value p)
    #   into shared memory behind one more barrier, instead of by all threads.
    # - FBFRAG: F_B read from its fragment-major copy (prepared.fb_fragments): one
    #   16-byte load per lane and (m-tile, k-chunk) instead of two 8-byte loads
    #   over eight rows.
    # - A_EXP_AFTER_WAIT: only loads before the grid dependency wait, exp(A_log)
    #   after it, so the wait does not first wait on the A_log load.
    SMEM_DECAYS = PREP_BULK = NORMD = FBFRAG = A_EXP_AFTER_WAIT = False
    FAS_PAD = CPF = 0
    # The MXFP8 output (E4M3 codes + 128x4-swizzled E8M0 scales, see outquant)
    # instead of the BF16 one: set on KdaSplitPS instances before compiling.
    QUANT_OUT = False

    def __init__(
        self, heads, tokens, gate_mode, has_bias, conv_dim_first, window, items, rq
    ):
        super().__init__(
            heads, tokens, gate_mode, has_bias, conv_dim_first, window, items
        )
        self.items, self.rq = items, rq
        self.parts, self.block_bytes = block_layout(tokens, rq)

    @cute.jit
    def __call__(self, *args):
        launch(
            self.prep_kernel,
            args,
            self.items,
            PREP_THREADS,
            min_blocks_per_mp=self.PREP_MIN_BLOCKS,
        )
        launch(
            self.scan_kernel,
            args,
            self.items,
            GROUP_THREADS,
            min_blocks_per_mp=SCAN_MIN_BLOCKS,
        )

    @cute.jit
    def fb_load(
        self, f_b, wr, head, warp, m: cutlass.Constexpr, group_id, quarter, lane
    ):
        """The gate MMA's A fragments of m-tile m (eight k-chunks) into wr."""
        for chunk in cutlass.range_constexpr(8):
            if cutlass.const_expr(self.FBFRAG):
                row = ((head * 4 + warp) * 2 + m) * 16 + chunk * 2 + lane // 16
                words = load_weight_u32x4(at(f_b, row, (lane % 16) * 8))
                for e_ in cutlass.range_constexpr(4):
                    wr[chunk, e_] = words[e_]
            else:
                feature = head * K + 32 * warp + 16 * m + group_id
                col = 16 * chunk + 4 * quarter
                low = load_weight_bf16x4(at(f_b, feature, col))
                high = load_weight_bf16x4(at(f_b, feature + 8, col))
                wr[chunk, 0], wr[chunk, 2] = low
                wr[chunk, 1], wr[chunk, 3] = high

    @cute.jit
    def conv_prefetch(self, args, item):
        """CPF (thread 0): L2 prefetch of `item`'s conv window parts and old records
        (no bytes for a padded row)."""
        conv_state, corrections, key_gates = args[3], args[18], args[19]
        if item < self.items:
            head, request = item % self.heads, item // self.heads
            slot = Int32(args[8][request, 0])
            rec = Int32(args[20][request])
            if slot > 0:
                dim: cutlass.Constexpr = self.heads * K
                width: cutlass.Constexpr = conv_state.element_type.width // 8
                part_bytes: cutlass.Constexpr = K * self.window * width
                page = conv_state[Int64(slot), None, None]
                for part in cutlass.range_constexpr(3):
                    prefetch_bytes(at(page, part * dim + head * K, 0), part_bytes)
                if rec >= 0:
                    RQ: cutlass.Constexpr = corrections.shape[2]
                    prefetch_bytes(at(key_gates, rec, head, 0, 0), RQ * 2 * K * 2)
                    prefetch_bytes(at(corrections, rec, head, 0, 0), RQ * K * 4)

    @cute.jit
    def bulk_stage_pre(self, args, convs, kgs, us, head, slot, rec, sbar):
        """PREP_BULK (thread 0): expect every staging byte of the item on sbar, then
        the conv window parts (dim-first: one contiguous K x window block each) and
        the old records (key / gate and corrections of (rec, head): contiguous RQ
        rows)."""
        conv_state, corrections, key_gates = args[3], args[18], args[19]
        T: cutlass.Constexpr = self.tokens
        RQ: cutlass.Constexpr = corrections.shape[2]
        dim: cutlass.Constexpr = self.heads * K
        width: cutlass.Constexpr = conv_state.element_type.width // 8
        conv_bytes: cutlass.Constexpr = 3 * K * self.window * width
        row_bytes: cutlass.Constexpr = 5 * T * K * 2  # x (3 parts), gate, f_a
        rec_bytes: cutlass.Constexpr = RQ * 2 * K * 2 + RQ * K * 4
        total = Int32(0)
        if slot > 0:
            total = Int32(conv_bytes + row_bytes)
            if rec >= 0:
                total = Int32(conv_bytes + row_bytes + rec_bytes)
        cute.arch.mbarrier_arrive_and_expect_tx(sbar, total)
        if slot > 0:
            page = conv_state[Int64(slot), None, None]
            part_bytes: cutlass.Constexpr = conv_bytes // 3
            for part in cutlass.range_constexpr(3):
                source = at(page, part * dim + head * K, 0)
                copy_g2s(at(convs, part, 0), source, part_bytes, sbar)
            if rec >= 0:
                kg_source = at(key_gates, rec, head, 0, 0)
                copy_g2s(at(kgs, 0, 0), kg_source, RQ * 2 * K * 2, sbar)
                us_source = at(corrections, rec, head, 0, 0)
                copy_g2s(at(us, 0, 0), us_source, RQ * K * 4, sbar)

    @cute.jit
    def bulk_stage_rows(self, args, xs, gs, fas, head, request, sbar, p):
        """PREP_BULK (lanes 0 .. 5 T - 1 of warp 0, after the grid dependency wait):
        the step's projected rows, one bulk copy per lane (lane l: token l // 5,
        kind l % 5 = x part 0..2, gate, f_a) on sbar."""
        x, f_a, gate = args[0], args[4], args[11]
        T: cutlass.Constexpr = self.tokens
        dim: cutlass.Constexpr = self.heads * K
        if p < 5 * T:
            t, kind = p // 5, p % 5
            token = request * T + t
            if kind < 3:
                source = at(x, token, kind * dim + head * K)
                copy_g2s(at(xs, t, kind, 0), source, K * 2, sbar)
            elif kind == 3:
                copy_g2s(at(gs, t, 0), at(gate, token, head * K), K * 2, sbar)
            else:
                copy_g2s(at(fas, t, 0), at(f_a, token, 0), K * 2, sbar)

    @cute.jit
    def block_views(self, base):
        """Row-major views (as `alloc`), not CuTe's default column-major layout."""
        out = []
        for _, off, dt, shape in self.parts:
            stride = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
            out.append(view(base, off, dt, shape, stride))
        return tuple(out)

    # ------------------------------------------------------------------ prep kernel
    @cute.kernel
    def prep_kernel(self, args):
        conv_state, blocks = args[3], args[22]
        T: cutlass.Constexpr = self.tokens
        RQ: cutlass.Constexpr = args[18].shape[2]
        tid, _, _ = cute.arch.thread_idx()
        item, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(self.GLOBAL_BLOCK):
            ops = self.block_views(at(blocks, item, 0))
        else:
            raw = alloc(smem, Uint8, self.block_bytes, align=128)
            ops = self.block_views(raw.iterator)
        conv_type: cutlass.Constexpr = conv_state.element_type
        if cutlass.const_expr(self.conv_dim_first):
            convs = alloc(smem, conv_type, (3, K * self.window), align=16)
        else:
            convs = alloc(smem, conv_type, (3, 3 * K), align=16)
        xs = alloc(smem, BFloat16, (T, 3, K), align=16)
        gs = alloc(smem, BFloat16, (T, K), align=16)
        fas = alloc(smem, BFloat16, (T, K + self.FAS_PAD), align=16)
        kgs = alloc(smem, BFloat16, (RQ, 2 * K), align=16)
        us = alloc(smem, Float32, (RQ, K), align=16)
        sums = alloc(smem, Float32, (32, 4))
        psums = alloc(smem, Float32, (64, 4))
        staging = (convs, xs, gs, fas, sums, psums, kgs, us)
        decays, sbar, norms = None, None, None
        if cutlass.const_expr(self.GLOBAL_BLOCK and self.SMEM_DECAYS):
            decays = alloc(smem, Float32, (T, K), align=16)
        bulk: cutlass.Constexpr = self.PREP_BULK and self.conv_dim_first
        if cutlass.const_expr(bulk):
            if cutlass.const_expr(self.NORMD):
                norms = alloc(smem, Float32, 32, align=16)
            sbar = alloc(smem, cutlass.Uint64, 1, align=8).iterator
            if tid == 0:
                cute.arch.mbarrier_init(sbar, 1)
                cute.arch.mbarrier_init_fence()
            sync_threads(1, PREP_THREADS)
        head, request, slot, rec, n, offset = self.item_info(args, Int32(item))
        if cutlass.const_expr(bulk):
            if tid == 0:
                self.bulk_stage_pre(args, convs, kgs, us, head, slot, rec, sbar)
        else:
            if slot > 0:
                self.stage_conv(args, convs, tid, head, slot, offset)
                if rec >= 0:
                    self.stage_records(args, kgs, us, tid, head, rec)
        cute.arch.cp_async_commit_group()
        self.prep_item(args, tid, Int32(item), staging, ops, decays, sbar, norms)
        if cutlass.const_expr(not self.GLOBAL_BLOCK):
            fence_async_shared()
            sync_threads(1, PREP_THREADS)
            if tid == 0:
                store_bulk(at(blocks, item, 0), raw.iterator, self.block_bytes)
                wait_bulk_all()
        else:
            if cutlass.const_expr(self.conv_dim_first):  # noqa: SIM102
                if tid == 0:
                    wait_bulk_all()

    @cute.jit
    def prep_item(
        self, args, p, item, staging, ops, decays=None, sbar=None, norms=None
    ):
        """One item's prep (thread p = channel p). `decays`: the gate decays' shared
        exchange rows (SMEM_DECAYS; else the block's chunk-vector rows), `sbar`: the
        staging mbarrier (PREP_BULK), `norms`: the norm factors (NORMD)."""
        x, weights, bias, conv_state, f_a, beta, a_log, dt_bias, slots = args[:9]
        state, output, gate, norm_weight, lower_bound, scale, eps, f_b = args[9:17]
        key_gates = args[19]
        xv_s, kp_s, dn_s, u_s, v_s, g_s, beta_s, pr_s, meta = ops
        convs, xs, gs, fas, sums, psums, kgs, us = staging
        T: cutlass.Constexpr = self.tokens
        H: cutlass.Constexpr = self.heads
        RQ: cutlass.Constexpr = args[18].shape[2]
        NP: cutlass.Constexpr = pair_count(T)
        P2: cutlass.Constexpr = 1 << (NP - 1).bit_length()
        NS: cutlass.Constexpr = 1 << (2 * T + RQ - 1).bit_length()  # norms
        dim: cutlass.Constexpr = H * K
        lane, warp = p % 32, p // 32
        group_id, quarter = lane >> 2, lane & 3
        c = p
        bar = 1
        conv_type: cutlass.Constexpr = conv_state.element_type
        head, request, slot, rec, n, offset = self.item_info(args, item)
        token = request * T
        blk = 0
        if cutlass.const_expr(decays is None):
            decays = xv_s[blk, None, None]  # rows t < T, overwritten later
        wr = cute.make_rmem_tensor((8, 4), Uint32)
        wr2 = cute.make_rmem_tensor((8, 4), Uint32)
        self.fb_load(f_b, wr, head, warp, 0, group_id, quarter, lane)
        if cutlass.const_expr(self.EARLY_FB2):
            self.fb_load(f_b, wr2, head, warp, 1, group_id, quarter, lane)
        all_coeff = [
            [Float32(weights[part_, i, head * K + c]) for i in range(4)]
            for part_ in range(3)
        ]
        dts = [
            [
                Float32(dt_bias[head * K + 32 * warp + 16 * m_ + group_id + 8 * h_])
                for h_ in range(2)
            ]
            for m_ in range(2)
        ]
        dt_c_pre = Float32(dt_bias[head * K + c])
        a_log_pre = Float32(a_log[head])
        if cutlass.const_expr(not self.A_EXP_AFTER_WAIT):
            a_pre = triton_exp(a_log_pre)
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.A_EXP_AFTER_WAIT):
            a_pre = triton_exp(a_log_pre)
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(sbar is not None):
            if slot > 0:
                self.bulk_stage_rows(args, xs, gs, fas, head, request, sbar, p)
            if cutlass.const_expr(self.CPF > 0):  # noqa: SIM102
                if p == 0:
                    self.conv_prefetch(args, item + self.CPF)
            wait(sbar, 0, scope="cta")
        else:
            if slot > 0:
                self.stage_rows(args, xs, gs, fas, p, head, request)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            sync_threads(bar, PREP_THREADS)
        if slot > 0:
            beta_value = Float32(0)
            if p < T:
                beta_value = Float32(beta[token + p, head])
            a = a_pre

            # Convolution + SiLU of q, k, v (thread c: channel c of each part).
            values = cute.make_rmem_tensor((3, T), Float32)
            conv_page = conv_state[Int64(slot), None, None]
            for part in cutlass.range_constexpr(3):
                channel = part * dim + head * K + c
                taps = cute.make_rmem_tensor(3, conv_type)
                for t in cutlass.range_constexpr(3):
                    if cutlass.const_expr(self.conv_dim_first):
                        taps[t] = convs[part, c * self.window + offset + t]
                    else:
                        taps[t] = convs[part, t * K + c]
                coeff = all_coeff[part]
                inputs = [xs[t, part, c] for t in range(T)]
                for t in cutlass.range_constexpr(T):
                    accum = Float32(0)
                    if cutlass.const_expr(self.has_bias):
                        accum = Float32(bias[channel])
                    for i in cutlass.range_constexpr(4):
                        tap = t + i
                        term = taps[tap] if tap < 3 else inputs[tap - 3]
                        accum = fma(Float32(term), coeff[i], accum)
                    values[part, t] = self.silu(accum)
                if cutlass.const_expr(self.conv_dim_first):
                    row = c * self.window
                    convs[part, row] = conv_type(taps[1])
                    convs[part, row + 1] = conv_type(taps[2])
                    for t in cutlass.range_constexpr(T):
                        convs[part, row + 2 + t] = conv_type(inputs[t])
                else:
                    conv_page[channel, 0] = conv_type(taps[1])
                    conv_page[channel, 1] = conv_type(taps[2])
                    for t in cutlass.range_constexpr(T):
                        conv_page[channel, 2 + t] = conv_type(inputs[t])
            if cutlass.const_expr(self.conv_dim_first):
                fence_async_shared()
            for t in cutlass.range_constexpr(T):
                v_s[blk, t, c] = values[2, t]
                g_s[blk, t, c] = gs[t, c]
            # The old records (staged) are read; the new key records go out.
            old_keys = cute.make_rmem_tensor(RQ, Float32)
            old_gates = cute.make_rmem_tensor(RQ, Float32)
            for t in cutlass.range_constexpr(RQ):
                live_t = t < n
                old_keys[t] = Float32(0)
                old_gates[t] = Float32(0)
                u_old = Float32(0)
                if live_t:
                    old_keys[t] = Float32(kgs[t, c])
                    old_gates[t] = Float32(kgs[t, K + c])
                    u_old = us[t, c]
                u_s[blk, t, c] = u_old
            if rec >= 0:
                for t in cutlass.range_constexpr(T):
                    key_gates[rec, head, t, c] = BFloat16(values[1, t])

            # q, k and old key norms (one reduction).
            squares = [Float32(0) for _ in range(NS)]
            for t in cutlass.range_constexpr(T):
                squares[2 * t] = values[0, t] * values[0, t]
                squares[2 * t + 1] = values[1, t] * values[1, t]
            for t in cutlass.range_constexpr(RQ):
                squares[2 * T + t] = old_keys[t] * old_keys[t]
            self.block_sums(squares, sums, p, NS)

            # Gate projection: the decays (into the chunk vector rows) and raw
            # gates (records).
            for m in cutlass.range_constexpr(2):
                if cutlass.const_expr(m == 1):
                    if cutlass.const_expr(self.EARLY_FB2):
                        for chunk in cutlass.range_constexpr(8):
                            for e_ in cutlass.range_constexpr(4):
                                wr[chunk, e_] = wr2[chunk, e_]
                    else:
                        self.fb_load(f_b, wr, head, warp, 1, group_id, quarter, lane)
                chains: cutlass.Constexpr = 4 if self.gate_mode == 1 else 1
                acc = zeros((chains, 4), Float32)
                for chunk in cutlass.range_constexpr(8):
                    chain: cutlass.Constexpr = chunk // 2 if self.gate_mode == 1 else 0
                    wa = tuple(wr[chunk, e] for e in range(4))
                    ab = load_shared_u32x2(
                        at(fas, group_id % T, 16 * chunk + 4 * quarter)
                    )
                    mma_into(acc[chain, None], wa, ab, bf16=True)
                for e in cutlass.range_constexpr(4):
                    t = 2 * quarter + e % 2
                    feature = 32 * warp + 16 * m + group_id + 8 * (e // 2)
                    value = acc[0, e]
                    if cutlass.const_expr(self.gate_mode == 1):
                        value = Float32(0) + (
                            ((value + acc[1, e]) + acc[2, e]) + acc[3, e]
                        )
                    raw_g = Float32(BFloat16(value))
                    if t < T:
                        dt = dts[m][e // 2]
                        decays[t, feature] = self.decay(a, raw_g, dt, lower_bound)
                        if rec >= 0:
                            key_gates[rec, head, t, K + feature] = BFloat16(raw_g)
            if p < T:
                beta_s[blk, p] = triton_sigmoid(beta_value)
            dt_c = dt_c_pre
            old_decays = cute.make_rmem_tensor(RQ, Float32)
            for t in cutlass.range_constexpr(RQ):
                old_decays[t] = self.decay(a, old_gates[t], dt_c, lower_bound)
            sync_threads(bar, PREP_THREADS)  # norm sums, decays
            if cutlass.const_expr(self.conv_dim_first):  # noqa: SIM102
                if p == 0:
                    size: cutlass.Constexpr = K * self.window * conv_type.width // 8
                    for part in cutlass.range_constexpr(3):
                        channel0 = part * dim + head * K
                        store_bulk(at(conv_page, channel0, 0), at(convs, part, 0), size)

            # Normalized q, k; the chunk vectors (over this channel's decays).
            ds = cute.make_rmem_tensor(T, Float32)
            for t in cutlass.range_constexpr(T):
                ds[t] = decays[t, c]
            qs = cute.make_rmem_tensor(T, Float32)
            ks = cute.make_rmem_tensor(T, Float32)
            gamma = Float32(1)
            fqs, fks = [None] * T, [None] * T
            if cutlass.const_expr(norms is not None):
                if p < 2 * T + RQ:
                    tot = self.quad_sum(sums[p, None])
                    if p < 2 * T:
                        norms[p] = reciprocal(sqrt_approx(tot + 1.0e-6))
                    else:
                        norms[p] = cute.math.rsqrt(tot + Float32(1e-6))
                sync_threads(bar, PREP_THREADS)  # norm factors
                for t in cutlass.range_constexpr(T):
                    fqs[t], fks[t] = norms[2 * t], norms[2 * t + 1]
            for t in cutlass.range_constexpr(T):
                if cutlass.const_expr(norms is None):
                    qn = self.quad_sum(sums[2 * t, None]) + 1.0e-6
                    kn = self.quad_sum(sums[2 * t + 1, None]) + 1.0e-6
                    fqs[t] = reciprocal(sqrt_approx(qn))
                    fks[t] = reciprocal(sqrt_approx(kn))
                qs[t] = mul_rn(mul_rn(values[0, t], fqs[t]), scale)
                ks[t] = mul_rn(values[1, t], fks[t])
                gamma = gamma * ds[t]
                xv_s[blk, t, c] = gamma * ks[t]
                xv_s[blk, T + t, c] = gamma * qs[t]
            # The replay keys (zero past n) and D_n.
            fd = Float32(1)
            for r in cutlass.range_constexpr(RQ):
                t = RQ - 1 - r
                weighted = Float32(0)
                if t < n:
                    if cutlass.const_expr(norms is not None):
                        kn_old = old_keys[t] * norms[2 * T + t]
                    else:
                        total = self.quad_sum(sums[2 * T + t, None])
                        kn_old = old_keys[t] * cute.math.rsqrt(total + Float32(1e-6))
                    weighted = kn_old * fd
                    fd = fd * old_decays[t]
                kp_s[blk, t, c] = weighted
            dn_s[blk, c] = fd
            # The pair products, 32 at a time.
            for g in cutlass.range_constexpr(-(-P2 // 32)):
                size_g: cutlass.Constexpr = min(32, P2)
                products = [Float32(0) for _ in range(size_g)]
                for s in cutlass.range_constexpr(T):
                    p_st = Float32(1)
                    for t in cutlass.range_constexpr(s, T):
                        if cutlass.const_expr(t > s):
                            p_st = p_st * ds[t]
                        weighted = ks[s] * p_st
                        if cutlass.const_expr(t > s):
                            idx = a_index(t, s)
                            if cutlass.const_expr(32 * g <= idx < 32 * g + size_g):
                                products[idx - 32 * g] = weighted * ks[t]
                        idx = b_index(T, t, s)
                        if cutlass.const_expr(32 * g <= idx < 32 * g + size_g):
                            products[idx - 32 * g] = weighted * qs[t]
                total, selected = scatter_reduce(products, lane, size_g)
                if lane % (32 // size_g) == 0:
                    psums[32 * g + selected, warp] = total
            sync_threads(bar, PREP_THREADS)
            if p < P2:
                pr_s[blk, p] = self.quad_sum(psums[p, None])
            if p == 0:
                meta[blk, 0] = 1
                meta[blk, 1] = request
                meta[blk, 2] = head
                meta[blk, 3] = token
                meta[blk, 4] = n
                meta[blk, 5] = rec
                meta[blk, 6] = slot
        else:
            if p == 0:
                meta[blk, 0] = 0
            for t in cutlass.range_constexpr(T):
                if cutlass.const_expr(self.QUANT_OUT):
                    # A padded row's codes and scales (quantized zeros).
                    codes, scales = args[QUANT_ARG], args[QUANT_ARG + 1]
                    codes[token + t, head * K + c] = Uint8(0)
                    if c % 32 == 0:
                        cols: cutlass.Constexpr = padded_cols(output.shape[1])
                        idx = scale_index(token + t, head * 4 + c // 32, cols)
                        scales[idx] = Uint8(0)
                else:
                    output[token + t, head * K + c] = BFloat16(0)

    # ------------------------------------------------------------------ scan kernel
    @cute.kernel
    def scan_kernel(self, args):
        state, corrections, blocks = args[9], args[18], args[22]
        T: cutlass.Constexpr = self.tokens
        RQ: cutlass.Constexpr = corrections.shape[2]
        t_g, _, _ = cute.arch.thread_idx()
        item, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        page = alloc(smem, Float32, K * K, align=1024)
        raw = alloc(smem, Uint8, self.block_bytes, align=128)
        dots = alloc(smem, Float32, (K, 2 * T + 1))
        out_sums = alloc(smem, Float32, (2, 8, 4))
        bars = smem.allocate(cutlass.Uint64, 1)
        full = bars
        ops = self.block_views(raw.iterator)
        xv_s, kp_s, dn_s, u_s, v_s, g_s, beta_s, pr_s, meta = ops
        head, request = Int32(item) % self.heads, Int32(item) // self.heads
        slot = Int32(args[8][request, 0])
        if t_g == 0:
            cute.arch.mbarrier_init(full, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if t_g == 0:
            page_bytes = Int32(0)
            if slot > 0:
                page_bytes = Int32(PAGE_BYTES)
            cute.arch.mbarrier_arrive_and_expect_tx(full, page_bytes + self.block_bytes)
            if slot > 0:
                source = state[Int64(slot), None, None, None]
                for i in cutlass.range_constexpr(PAGE_BYTES // COPY_BYTES):
                    rows: cutlass.Constexpr = COPY_BYTES // (K * 4)
                    copy_g2s(
                        page.iterator + i * rows * K,
                        at(source, head, i * rows, 0),
                        COPY_BYTES,
                        full,
                    )
        cute.arch.griddepcontrol_wait()
        if t_g == 0:
            copy_g2s(raw.iterator, at(blocks, item, 0), self.block_bytes, full)
        cute.arch.griddepcontrol_launch_dependents()
        lane_in, base_row = t_g % LANES, t_g // LANES
        nw = args[12][t_g % K]
        b = 0
        j = 0
        wait(full, 0, scope="cta")
        history = cute.make_rmem_tensor((ROWS, CHUNKS, 4), Float32)
        for r in cutlass.range_constexpr(ROWS):
            for c in cutlass.range_constexpr(CHUNKS):
                row = base_row + 32 * r
                values = load_shared_f32x4(
                    page.iterator + row * K + 4 * (lane_in + LANES * c)
                )
                for e in cutlass.range_constexpr(4):
                    history[r, c, e] = values[e]
        if meta[b, 0] != 0:
            head, token, n = meta[b, 2], meta[b, 3], meta[b, 4]
            rec, slot = meta[b, 5], meta[b, 6]
            destination = state[Int64(slot), None, None, None]
            # Replay: S_n = S_0 D_n + sum_t u_t (kn_t P_t), stored when n > 0.
            u = cute.make_rmem_tensor((ROWS, RQ), Float32)
            for r in cutlass.range_constexpr(ROWS):
                for t in cutlass.range_constexpr(RQ):
                    u[r, t] = u_s[b, t, base_row + 32 * r]
            for c in cutlass.range_constexpr(CHUNKS):
                key = 4 * (lane_in + LANES * c)
                d4 = load_shared_f32x4(at(dn_s, b, key))
                final = zeros((ROWS, 4), Float32)
                for t in cutlass.range_constexpr(RQ):
                    k4 = load_shared_f32x4(at(kp_s, b, t, key))
                    for r in cutlass.range_constexpr(ROWS):
                        for pp in cutlass.range_constexpr(2):
                            pair = fma2(
                                (u[r, t], u[r, t]),
                                (k4[2 * pp], k4[2 * pp + 1]),
                                (final[r, 2 * pp], final[r, 2 * pp + 1]),
                            )
                            final[r, 2 * pp], final[r, 2 * pp + 1] = pair
                for r in cutlass.range_constexpr(ROWS):
                    for pp in cutlass.range_constexpr(2):
                        pair = fma2(
                            (history[r, c, 2 * pp], history[r, c, 2 * pp + 1]),
                            (d4[2 * pp], d4[2 * pp + 1]),
                            (final[r, 2 * pp], final[r, 2 * pp + 1]),
                        )
                        history[r, c, 2 * pp], history[r, c, 2 * pp + 1] = pair
                    store_shared_f32x4(
                        page.iterator + (base_row + 32 * r) * K + key,
                        [history[r, c, e] for e in range(4)],
                    )
            # The checkpoint (staged in the shared page): one bulk store.
            fence_async_shared()
            sync_threads(4, GROUP_THREADS)
            if t_g == 0:  # noqa: SIM102
                if n > 0:
                    store_bulk(at(destination, head, 0, 0), page.iterator, PAGE_BYTES)
            # The 2q dot products of each row, two rows at a time.
            for half in cutlass.range_constexpr(2):
                acc = zeros((2, 2 * T, 2), Float32)
                for c in cutlass.range_constexpr(CHUNKS):
                    key = 4 * (lane_in + LANES * c)
                    for jj in cutlass.range_constexpr(2 * T):
                        x4 = load_shared_f32x4(at(xv_s, b, jj, key))
                        for rr in cutlass.range_constexpr(2):
                            r = 2 * half + rr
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
                for rr in cutlass.range_constexpr(2):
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
                            red[i] = keep + cute.arch.shuffle_sync_bfly(send, offset)
                        if upper:
                            selected += size
                    row = base_row + 32 * (2 * half + rr)
                    for i in cutlass.range_constexpr(2):
                        if selected + i < 2 * T:
                            dots[row, selected + i] = red[i]
            sync_threads(3, GROUP_THREADS)
            # Per row (thread t_g < 128): the q x q substitution and the outputs
            # (into the block's chunk vectors, read by now).
            if t_g < K:
                us_new = zeros(T, Float32)
                for t in cutlass.range_constexpr(T):
                    total = dots[t_g, t]
                    for s in cutlass.range_constexpr(t):
                        total = fma(pr_s[b, a_index(t, s)], us_new[s], total)
                    us_new[t] = (v_s[b, t, t_g] - total) * beta_s[b, t]
                for t in cutlass.range_constexpr(T):
                    o = dots[t_g, T + t]
                    for s in cutlass.range_constexpr(t + 1):
                        o = fma(pr_s[b, b_index(T, t, s)], us_new[s], o)
                    xv_s[b, t, t_g] = Float32(BFloat16(o))
                    if rec >= 0:
                        corrections[rec, head, t, t_g] = us_new[t]
            self.epilogue(args, t_g, j, b, head, token, xv_s, g_s,
                          out_sums[j % 2, None, None], nw)  # fmt: skip
        if t_g == 0:
            wait_bulk_all()


class KdaSplitWSGlobal(KdaSplitWS):
    """Operand blocks written straight to global memory, six prep CTAs per SM."""

    GLOBAL_BLOCK, PREP_MIN_BLOCKS, EARLY_FB2 = True, 6, False


def _round16(n):
    return -(-n // 16) * 16


class KdaSplitWF(KdaSplitWS):
    """KdaSplitWS's prep and scan of an item in one CTA (256 threads, two per SM):
    threads 0-127 run the prep into the operand block in shared memory, then the
    CTA runs the scan on it, without the block's global store and reload and the
    second launch between them. The scan's dot rows reuse the prep's staging rows
    (projected rows and old records: dead once the block is written; the conv
    window, still read by its bulk store, is not reused). Per item the same
    instructions in the same order as KdaSplitWS: every output, cache and record is
    bitwise equal. The prep runs with the prep-latency options of KdaSplitPS
    (the same values in the same order)."""

    PREP_BULK = NORMD = FBFRAG = A_EXP_AFTER_WAIT = True
    FAS_PAD = 16

    def staging_parts(self, conv_type, rq):
        """(name, byte offset, dtype, shape) of the prep staging rows (as
        prep_kernel allocates them) and the total bytes; the dot rows start at
        the projected rows' offset."""
        T = self.tokens
        conv_shape = (3, K * self.window) if self.conv_dim_first else (3, 3 * K)
        parts = [
            ("convs", conv_type, conv_shape),
            ("xs", BFloat16, (T, 3, K)),
            ("gs", BFloat16, (T, K)),
            ("fas", BFloat16, (T, K + self.FAS_PAD)),
            ("kgs", BFloat16, (rq, 2 * K)),
            ("us", Float32, (rq, K)),
            ("sums", Float32, (32, 4)),
            ("psums", Float32, (64, 4)),
            ("norms", Float32, (32,)),
        ]
        out, off = {}, 0
        for name, dt, shape in parts:
            n = 1
            for d in shape:
                n *= d
            out[name] = (off, dt, shape)
            off += _round16(n * (dt.width // 8))
        return out, off

    @cute.jit
    def __call__(self, *args):
        launch(
            self.fused_kernel,
            args,
            self.items,
            GROUP_THREADS,
            min_blocks_per_mp=SCAN_MIN_BLOCKS,
        )

    @cute.kernel
    def fused_kernel(self, args):
        conv_state, state, corrections = args[3], args[9], args[18]
        T: cutlass.Constexpr = self.tokens
        RQ: cutlass.Constexpr = corrections.shape[2]
        t_g, _, _ = cute.arch.thread_idx()
        item, _, _ = cute.arch.block_idx()
        conv_type: cutlass.Constexpr = conv_state.element_type
        smem = cutlass.utils.SmemAllocator()
        page = alloc(smem, Float32, K * K, align=1024)
        raw = alloc(smem, Uint8, self.block_bytes, align=128)
        bars = alloc(smem, cutlass.Uint64, 2, align=8)
        full, sbar = bars.iterator, bars.iterator + 1
        parts, staging_bytes = self.staging_parts(conv_type, RQ)
        dots_bytes: cutlass.Constexpr = K * (2 * T + 1) * 4 + 2 * 8 * 4 * 4
        stage = alloc(smem, Uint8, staging_bytes, align=128)
        sv = {}
        for name in ("convs", "xs", "gs", "fas", "kgs", "us", "sums", "psums", "norms"):
            off, dt, shape = parts[name]
            stride = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
            sv[name] = view(stage.iterator, off, dt, shape, stride)
        dots_off: cutlass.Constexpr = parts["xs"][0]
        assert parts["sums"][0] - dots_off >= dots_bytes, "dot rows over live staging"
        dots = view(stage.iterator, dots_off, Float32, (K, 2 * T + 1), (2 * T + 1, 1))
        out_sums = view(
            stage.iterator, dots_off + K * (2 * T + 1) * 4, Float32, (2, 8, 4),
            (32, 4, 1),
        )  # fmt: skip
        staging = (
            sv["convs"], sv["xs"], sv["gs"], sv["fas"], sv["sums"], sv["psums"],
            sv["kgs"], sv["us"],
        )  # fmt: skip
        ops = self.block_views(raw.iterator)
        xv_s, kp_s, dn_s, u_s, v_s, g_s, beta_s, pr_s, meta = ops
        bulk: cutlass.Constexpr = self.PREP_BULK and self.conv_dim_first
        norms = None
        if cutlass.const_expr(bulk and self.NORMD):
            norms = sv["norms"]
        prep_sbar = None
        if cutlass.const_expr(bulk):
            prep_sbar = sbar
        head, request = Int32(item) % self.heads, Int32(item) // self.heads
        slot = Int32(args[8][request, 0])
        if t_g == 0:
            cute.arch.mbarrier_init(full, 1)
            if cutlass.const_expr(bulk):
                cute.arch.mbarrier_init(sbar, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if t_g == 0:
            # The item's state page (the scan's), before the grid dependency wait.
            page_bytes = Int32(0)
            if slot > 0:
                page_bytes = Int32(PAGE_BYTES)
            cute.arch.mbarrier_arrive_and_expect_tx(full, page_bytes)
            if slot > 0:
                source = state[Int64(slot), None, None, None]
                for i in cutlass.range_constexpr(PAGE_BYTES // COPY_BYTES):
                    rows: cutlass.Constexpr = COPY_BYTES // (K * 4)
                    copy_g2s(
                        page.iterator + i * rows * K,
                        at(source, head, i * rows, 0),
                        COPY_BYTES,
                        full,
                    )
        # The prep (threads 0-127), as prep_kernel's, into the shared block.
        if t_g < PREP_THREADS:
            p_head, _, p_slot, rec, _, offset = self.item_info(args, Int32(item))
            if cutlass.const_expr(bulk):
                if t_g == 0:
                    self.bulk_stage_pre(
                        args, sv["convs"], sv["kgs"], sv["us"], p_head, p_slot, rec,
                        sbar,
                    )  # fmt: skip
            else:
                if p_slot > 0:
                    self.stage_conv(args, sv["convs"], t_g, p_head, p_slot, offset)
                    if rec >= 0:
                        self.stage_records(args, sv["kgs"], sv["us"], t_g, p_head, rec)
            cute.arch.cp_async_commit_group()
            self.prep_item(args, t_g, Int32(item), staging, ops, None, prep_sbar, norms)
        cute.arch.barrier()  # the operand block is in shared memory
        # The scan, as scan_kernel's after its block load.
        lane_in, base_row = t_g % LANES, t_g // LANES
        nw = args[12][t_g % K]
        b = 0
        j = 0
        wait(full, 0, scope="cta")
        history = cute.make_rmem_tensor((ROWS, CHUNKS, 4), Float32)
        for r in cutlass.range_constexpr(ROWS):
            for c in cutlass.range_constexpr(CHUNKS):
                row = base_row + 32 * r
                values = load_shared_f32x4(
                    page.iterator + row * K + 4 * (lane_in + LANES * c)
                )
                for e in cutlass.range_constexpr(4):
                    history[r, c, e] = values[e]
        if meta[b, 0] != 0:
            head, token, n = meta[b, 2], meta[b, 3], meta[b, 4]
            rec, slot = meta[b, 5], meta[b, 6]
            destination = state[Int64(slot), None, None, None]
            u = cute.make_rmem_tensor((ROWS, RQ), Float32)
            for r in cutlass.range_constexpr(ROWS):
                for t in cutlass.range_constexpr(RQ):
                    u[r, t] = u_s[b, t, base_row + 32 * r]
            for c in cutlass.range_constexpr(CHUNKS):
                key = 4 * (lane_in + LANES * c)
                d4 = load_shared_f32x4(at(dn_s, b, key))
                final = zeros((ROWS, 4), Float32)
                for t in cutlass.range_constexpr(RQ):
                    k4 = load_shared_f32x4(at(kp_s, b, t, key))
                    for r in cutlass.range_constexpr(ROWS):
                        for pp in cutlass.range_constexpr(2):
                            pair = fma2(
                                (u[r, t], u[r, t]),
                                (k4[2 * pp], k4[2 * pp + 1]),
                                (final[r, 2 * pp], final[r, 2 * pp + 1]),
                            )
                            final[r, 2 * pp], final[r, 2 * pp + 1] = pair
                for r in cutlass.range_constexpr(ROWS):
                    for pp in cutlass.range_constexpr(2):
                        pair = fma2(
                            (history[r, c, 2 * pp], history[r, c, 2 * pp + 1]),
                            (d4[2 * pp], d4[2 * pp + 1]),
                            (final[r, 2 * pp], final[r, 2 * pp + 1]),
                        )
                        history[r, c, 2 * pp], history[r, c, 2 * pp + 1] = pair
                    store_shared_f32x4(
                        page.iterator + (base_row + 32 * r) * K + key,
                        [history[r, c, e] for e in range(4)],
                    )
            fence_async_shared()
            sync_threads(4, GROUP_THREADS)
            if t_g == 0:  # noqa: SIM102
                if n > 0:
                    store_bulk(at(destination, head, 0, 0), page.iterator, PAGE_BYTES)
            for half in cutlass.range_constexpr(2):
                acc = zeros((2, 2 * T, 2), Float32)
                for c in cutlass.range_constexpr(CHUNKS):
                    key = 4 * (lane_in + LANES * c)
                    for jj in cutlass.range_constexpr(2 * T):
                        x4 = load_shared_f32x4(at(xv_s, b, jj, key))
                        for rr in cutlass.range_constexpr(2):
                            r = 2 * half + rr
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
                for rr in cutlass.range_constexpr(2):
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
                            red[i] = keep + cute.arch.shuffle_sync_bfly(send, offset)
                        if upper:
                            selected += size
                    row = base_row + 32 * (2 * half + rr)
                    for i in cutlass.range_constexpr(2):
                        if selected + i < 2 * T:
                            dots[row, selected + i] = red[i]
            sync_threads(3, GROUP_THREADS)
            if t_g < K:
                us_new = zeros(T, Float32)
                for t in cutlass.range_constexpr(T):
                    total = dots[t_g, t]
                    for s in cutlass.range_constexpr(t):
                        total = fma(pr_s[b, a_index(t, s)], us_new[s], total)
                    us_new[t] = (v_s[b, t, t_g] - total) * beta_s[b, t]
                for t in cutlass.range_constexpr(T):
                    o = dots[t_g, T + t]
                    for s in cutlass.range_constexpr(t + 1):
                        o = fma(pr_s[b, b_index(T, t, s)], us_new[s], o)
                    xv_s[b, t, t_g] = Float32(BFloat16(o))
                    if rec >= 0:
                        corrections[rec, head, t, t_g] = us_new[t]
            self.epilogue(args, t_g, j, b, head, token, xv_s, g_s,
                          out_sums[j % 2, None, None], nw)  # fmt: skip
        if t_g == 0:
            wait_bulk_all()
