# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused DSA indexer front: the q_a RMSNorm, the wq_b projection (N 4096, K 1536) and
DsaIndex in one cluster kernel, the indexer path's only step before the scoring when
the MLA query is forked off it (overlap.py "front").

A cluster of 4 CTAs owns one indexer head (128 wq_b rows); CTA `part` holds their
K quarter (384 columns) in shared memory, bulk-loaded before the PDL wait. After it:

- the batch's q_a quarter; each row's sum of squares of the quarter goes to every
  CTA of the cluster, which add the four in the same order (the RMSNorm in place,
  BF16, as MlaQuery's scalar form computes it);
- BF16 MMAs (FP32 accumulation): warp w owns head columns 16w..16w+15;
- the partial [B, 128] sums go (one bulk copy per owner) to the CTA owning each
  row (a quarter of the rows each), which adds the four in order, rounds to BF16
  (the projection's output) and quantizes the head as DsaIndex does: FP8 with a
  power-of-two scale, folded into the BF16 head weight;
- CTA head * 4 + part (< B) also inserts that row's indexer key (DsaIndex's code)."""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    alloc,
    asm,
    at,
    bf16x2,
    copy_evict,
    copy_g2s,
    copy_s2cluster,
    float_bits,
    fma,
    launch,
    load_words,
    mma_into,
    pack_fp8,
    query_norm_rsqrt,
    smem_words,
    store_shared_words,
    store_words,
    unpack_bf16,
    view,
    wait,
    warp_sum,
    zeros,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.mla.query import pow2_ceil

from .index import (
    DIM,
    FP4_WEIGHT,
    HEADS,
    Q_REPL,
    insert_key,
    is_fp4_cache,
    quantize_fp4_query,
)

CLUSTER = 4
KQ = 1536 // CLUSTER  # K columns per CTA
KS = KQ + 32  # padded shared row (elements): 832 B, conflict-free 16 B fragments
CHUNKS = KQ // 8  # 16 B chunks per row quarter
NORM_ITERS = 2  # RMSNorm chunks per thread: ceil(8 rows x CHUNKS / 256)
# wq_b's K quarter arrives in WCH chunks of KC columns, each on its own barrier, so that
# the MMAs (in their usual
# order) start on the first chunks while the rest streams in.
WCH = int("1")
KC = KQ // WCH
# Register cap (min blocks per SM) so that a scorer CTA fits beside a front CTA. 0:
# none.
FRONT_MINB = int("4")
# Fragment form: wq_b relaid out at prepare (relayout_wq) so that each lane's m16n8k16 A
# fragment (wq_b rows 16 w + g, + 8; the K permutation of the row form) is one 16-byte
# shared load, and the MMA
# takes wq_b as A and the batch rows as B (no padding rows: one accumulator chain of 24
# MMAs per warp, the same
# 16 products per MMA in the same order). The K quarter arrives in FCH chunks (by kc),
# one barrier each.
FRAG = "1" == "1"
FCH = int("4")
# Fragment form: each thread's 4 partial sums (rows 2 q, 2 q + 1: owner CTA q) go
# straight from registers into the
# owner's reduction buffer (st.async to DSMEM, on its bar_red), instead of staging +
# barrier + bulk copies.
DIRECT = "1" == "1"
# x (this quarter of the 8 packed rows) loaded by the lanes that use it (warp b: row b,
# lane l: chunks l and l + 32,
# 16-byte global loads into registers) instead of 8 bulk copies into shared memory: the
# sum of squares (the same fma
# chain and warp sum), each warp's own rsqrt (no barrier) and the RMSNorm from
# registers.
LDGX = "1" == "1"
KSTEPS = KQ // 32  # 12 kc steps of 32 columns
assert KSTEPS % FCH == 0
KCC = KSTEPS // FCH  # kc steps per chunk
FRAG_ELEMS = 128 * KQ  # one CTA's wq_b slice (BF16 elements)


def relayout_wq(wq):
    """wq_b [4096, 1536] -> [128 CTAs (head * 4 + part), 49152]: CTA (head, part)'s rows
    head * 128 + [0, 128),
    columns part * 384 + [0, 384), in the order
    `[kc 12][s 2][warp 8][g 8][q 4][j 2][h 2][e 2]` of the element
    (row 16 warp + 8 h + g, column kc * 32 + 8 q + 4 s + 2 j + e): lane 4 g + q's 16
    bytes at (kc, s) are its A
    fragment (a0 a1 a2 a3 = (h, j) (0, 0) (1, 0) (0, 1) (1, 1))."""
    # head, warp, h, g, part, kc, q, s, j, e
    v = wq.view(HEADS, 8, 2, 8, CLUSTER, KSTEPS, 4, 2, 2, 2)
    return (
        v.permute(0, 4, 5, 7, 1, 3, 6, 8, 2, 9)
        .contiguous()
        .view(HEADS * CLUSTER, FRAG_ELEMS)
    )


# The scorer's first dependent reads (the logits scratch's last word, the row ends, the
# block table's first row)
# prefetched (cp.async.bulk.prefetch.L2) by one front thread at its start (all of them
# are inputs at launch).
# args[15]: that word's address.
SCORER_PREFETCH = "1" == "1"
SP_TABLE_BYTES = 4096  # the block table row's first bytes prefetched (1024 pages)


@asm()
def prefetch_l2(pointer, size):
    return (
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r,~{memory}",
        (Int64(pointer), Int32(size)),
    )


class IndexFront:
    """`batch` rows; `key`/`weight`: the wk and wv column offsets in the
    packed projection row; `mx`: key scales as packed UE8M0 (MX) bytes."""

    def __init__(self, batch: int, key: int, weight: int, mx: bool = False):
        self.batch, self.key, self.weight, self.mx = batch, key, weight, mx
        assert batch * CHUNKS <= 256 * NORM_ITERS
        self.mt = -(-batch // 16)  # M16 tiles
        self.rows = 16 * self.mt
        self.owned = -(-batch // CLUSTER)  # most rows a CTA owns

    @cute.jit
    def __call__(self, *args):
        options = dict(cluster=CLUSTER, preferred_smem_carveout=100)
        # register cap: a scorer CTA fits beside a front CTA
        if cutlass.const_expr(FRONT_MINB > 0):
            options["min_blocks_per_mp"] = FRONT_MINB
        launch(self.kernel, args, (CLUSTER, HEADS, 1), 256, **options)

    @cute.kernel
    def kernel(self, args):
        projected, w_qa, wq, norm_w, norm_b, cache, slots = args[0:7]
        q_out, w_out, eps, key_eps = args[7:11]
        table, ends = args[11:13]
        # args[13:15]: the flag words (handoff.py) and the exchange epochs, unused here.
        # (SCORER_PREFETCH) the logits scratch's last word's address (Int64)
        ticket_word = args[15]
        tid, _, _ = cute.arch.thread_idx()
        part, head, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        B, RP, MT, OW = self.batch, self.rows, self.mt, self.owned
        smem = cutlass.utils.SmemAllocator()
        NW = FCH if FRAG else WCH
        if cutlass.const_expr(FRAG):
            w = alloc(smem, BFloat16, (FRAG_ELEMS,), 128)
        else:
            w = alloc(smem, BFloat16, (128, KS), 128)
        x = alloc(smem, BFloat16, (RP, KS), 128)
        red = alloc(smem, Float32, (CLUSTER, OW, 128), 128)
        ss = alloc(smem, Float32, (CLUSTER, RP))
        rrs = alloc(smem, Float32, RP)
        bars = [smem.allocate(cutlass.Uint64, 8) for _ in range(3 + NW)]
        bar_x, bar_ss, bar_red = bars[:3]
        bars_w = bars[3:]
        # The partial sums, after the MMAs, in place of x: [RP, 128] FP32.
        stage = view(x.iterator, 0, Float32, (RP, 128), (128, 1))
        own = cutlass.max(0, cutlass.min(OW, B - part * OW))  # rows part * OW, ...
        if tid == 0:
            for bar in bars:
                cute.arch.mbarrier_init(bar, 1)
            cute.arch.mbarrier_init_fence()
            for bw in bars_w:
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bw, FRAG_ELEMS * 2 // FCH if FRAG else 128 * KC * 2
                )
            if cutlass.const_expr(not LDGX):
                cute.arch.mbarrier_arrive_and_expect_tx(bar_x, B * KQ * 2)
            cute.arch.mbarrier_arrive_and_expect_tx(bar_ss, CLUSTER * B * 4)
            cute.arch.mbarrier_arrive_and_expect_tx(bar_red, CLUSTER * own * 512)
        cute.arch.sync_threads()
        tci = head * CLUSTER + part  # this CTA's index
        if cutlass.const_expr(SCORER_PREFETCH):  # noqa: SIM102 (compile-time, then traced)
            if (tci == Int32(0)) & (tid == 32):
                prefetch_l2(ticket_word & Int64(-128), 128)
                prefetch_l2(ends.iterator.toint() & Int64(-16), 32)
                tbytes = cutlass.min(
                    Int32(table.shape[1]) * Int32(4), Int32(SP_TABLE_BYTES)
                )
                prefetch_l2(
                    at(table, 0, 0).toint() & Int64(-16),
                    (tbytes + Int32(31)) & Int32(-16),
                )
        cute.arch.cluster_arrive_relaxed()
        k0 = part * KQ
        if cutlass.const_expr(FRAG):
            # this CTA's relaid-out slice, in kc order, one bulk copy per chunk
            if tid == 0:
                for ch in cutlass.range_constexpr(FCH):
                    source = at(wq, head * CLUSTER + part, ch * (FRAG_ELEMS // FCH))
                    copy_evict(
                        w.iterator + ch * (FRAG_ELEMS // FCH),
                        source,
                        FRAG_ELEMS * 2 // FCH,
                        bars_w[ch],
                    )
        else:
            # this head's rows, their K quarter (bulk copies, chunk by chunk)
            if tid < 128:
                for ch in cutlass.range_constexpr(WCH):
                    source = at(wq, head * 128 + tid, k0 + ch * KC)
                    copy_evict(
                        w.iterator + tid * KS + ch * KC, source, KC * 2, bars_w[ch]
                    )
            for c in range(tid, (RP - B) * CHUNKS, 256):  # the M tile's padding rows
                b, j = B + c // CHUNKS, c % CHUNKS
                store_shared_words(x.iterator + b * KS + j * 8, (Uint32(0),) * 4)
        # The RMSNorm weights of this thread's chunks (static): loaded before the PDL
        # wait.
        # (Raw words: the load is not waited for until the RMSNorm.)
        if cutlass.const_expr(LDGX):
            assert B == 8 and CHUNKS <= 64  # warp b: row b; lane l: chunks l, l + 32
            gammas = [
                load_words(
                    w_qa.iterator + k0 + ((lane + 32 * h) % CHUNKS) * 8,
                    count=4,
                    mutable=True,
                )
                for h in range(2)
            ]
        else:
            gammas = [
                load_words(
                    w_qa.iterator + k0 + ((tid + 256 * h) % CHUNKS) * 8,
                    count=4,
                    mutable=True,
                )
                for h in range(NORM_ITERS)
            ]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        xw = []
        if cutlass.const_expr(LDGX):
            xw = [
                load_words(
                    at(projected, warp, k0 + ((lane + 32 * h) % CHUNKS) * 8),
                    count=4,
                    mutable=True,
                )
                for h in range(2)
            ]
        else:
            if tid < B:
                copy_g2s(x.iterator + tid * KS, at(projected, tid, k0), KQ * 2, bar_x)
        # The owned rows' head weights (read at the end).
        wv = Float32(0)
        if (warp < own) & (lane == 0):
            wv = Float32(projected[part * OW + warp, self.weight + head])
        if cutlass.const_expr(not LDGX):
            wait(bar_x)
        cute.arch.cluster_wait()  # the peers' barriers are initialized
        # Each row's sum of squares of this quarter, one row per warp, to every CTA.
        if cutlass.const_expr(LDGX):
            xtotal = Float32(0)
            for h in cutlass.range_constexpr(2):
                if lane + 32 * h < CHUNKS:
                    for word in xw[h]:
                        xlo, xhi = unpack_bf16(word)
                        xtotal = fma(xhi, xhi, fma(xlo, xlo, xtotal))
            xtotal = warp_sum(xtotal)
            if lane < CLUSTER:
                cute.arch.store_async_dsmem(
                    ss.iterator + part * RP + warp, float_bits(xtotal), bar_ss, lane
                )
        else:
            for b in range(warp, B, 8):
                total = Float32(0)
                for h in cutlass.range_constexpr(2):
                    j = lane + 32 * h
                    if j < CHUNKS:
                        for word in smem_words(x.iterator + b * KS + j * 8):
                            lo, hi = unpack_bf16(word)
                            total = fma(hi, hi, fma(lo, lo, total))
                total = warp_sum(total)
                if lane < CLUSTER:
                    destination = ss.iterator + part * RP + b
                    cute.arch.store_async_dsmem(
                        destination, float_bits(total), bar_ss, lane
                    )
        wait(bar_ss)
        if cutlass.const_expr(LDGX):
            # This warp's row: its rsqrt (the same sum), the RMSNorm of the lane's
            # chunks into x.
            xrr = query_norm_rsqrt(
                ((ss[0, warp] + ss[1, warp]) + ss[2, warp]) + ss[3, warp], eps
            )
            for h in cutlass.range_constexpr(2):
                if lane + 32 * h < CHUNKS:
                    xgamma: list = []
                    for word in gammas[h]:
                        xgamma += list(unpack_bf16(word))
                    xvalues: list = []
                    for word in xw[h]:
                        xvalues += list(unpack_bf16(word))
                    xwords = [
                        bf16x2(
                            xvalues[i] * xrr * xgamma[i],
                            xvalues[i + 1] * xrr * xgamma[i + 1],
                        )
                        for i in range(0, 8, 2)
                    ]
                    store_shared_words(
                        x.iterator + warp * KS + (lane + 32 * h) * 8, tuple(xwords)
                    )
        else:
            if tid < B:
                total = ((ss[0, tid] + ss[1, tid]) + ss[2, tid]) + ss[3, tid]
                rrs[tid] = query_norm_rsqrt(total, eps)
            cute.arch.sync_threads()
            for h in cutlass.range_constexpr(NORM_ITERS):  # the RMSNorm in place
                c = tid + 256 * h
                if c < B * CHUNKS:
                    b, j = c // CHUNKS, c % CHUNKS
                    rr = rrs[b]
                    gamma: list = []
                    for word in gammas[h]:
                        gamma += list(unpack_bf16(word))
                    source = x.iterator + b * KS + j * 8
                    values: list = []
                    for word in smem_words(source):
                        values += list(unpack_bf16(word))
                    words = [
                        bf16x2(
                            values[i] * rr * gamma[i], values[i + 1] * rr * gamma[i + 1]
                        )
                        for i in range(0, 8, 2)
                    ]
                    store_shared_words(source, tuple(words))
        cute.arch.sync_threads()
        # [RP, 384] x [384, 16] per warp. The lanes' K fragments are 8 contiguous
        # columns; A and B use the same K permutation (as MlaQuery.tiled).
        if cutlass.const_expr(FRAG):
            # D' [16 wq_b rows, 8 batch rows] += A' (wq_b fragment, one 16-byte load) x
            # B' (x rows, as the row
            # form's A: the same K permutation, so each MMA sums the same 16 products).
            facc = zeros((1, 4), Float32)
            wl = w.iterator + (warp * 32 + lane) * 8
            for kc in cutlass.range_constexpr(KSTEPS):
                if cutlass.const_expr(kc % KCC == 0):
                    wait(bars_w[kc // KCC])
                xa = load_words(
                    x.iterator + group * KS + kc * 32 + 8 * quarter,
                    count=4,
                    shared=True,
                )
                for s in cutlass.range_constexpr(2):
                    a = load_words(wl + (kc * 2 + s) * 2048, count=4, shared=True)
                    mma_into(facc[0, None], a, (xa[2 * s], xa[2 * s + 1]), bf16=True)
            if cutlass.const_expr(DIRECT):
                assert OW == 2
                # facc: (wq_b row g, batch rows 2 q, 2 q + 1), (row g + 8, the same):
                # owner q's red[part][row % 2].
                for i in cutlass.range_constexpr(4):
                    col = 16 * warp + group + 8 * (i // 2)
                    dst = red.iterator + (part * OW + (i % 2)) * 128 + col
                    cute.arch.store_async_dsmem(
                        dst, float_bits(facc[0, i]), bar_red, quarter
                    )
            else:
                cute.arch.sync_threads()  # x is consumed: the partials take its place
                # facc: (wq_b row g, batch rows 2 q, 2 q + 1), (row g + 8, the same):
                # stage [batch row, column].
                for i in cutlass.range_constexpr(4):
                    col = 16 * warp + group + 8 * (i // 2)
                    store_shared_words(
                        at(stage, 2 * quarter + (i % 2), col), (float_bits(facc[0, i]),)
                    )
        acc = zeros((MT * 2, 4), Float32)
        for kc in cutlass.range_constexpr(0 if FRAG else KQ // 32):
            if cutlass.const_expr((kc * 32) % KC == 0):
                wait(bars_w[kc * 32 // KC])
            k = kc * 32 + 8 * quarter
            z = [
                load_words(
                    w.iterator + (16 * warp + 8 * n + group) * KS + k,
                    count=4,
                    shared=True,
                )
                for n in range(2)
            ]
            for m in cutlass.range_constexpr(MT):
                xa, ya = (
                    load_words(x.iterator + r * KS + k, count=4, shared=True)
                    for r in (16 * m + group, 16 * m + group + 8)
                )
                for n in cutlass.range_constexpr(2):
                    for s in cutlass.range_constexpr(2):
                        a = (xa[2 * s], ya[2 * s], xa[2 * s + 1], ya[2 * s + 1])
                        bb = (z[n][2 * s], z[n][2 * s + 1])
                        mma_into(acc[m * 2 + n, None], a, bb, bf16=True)
        if cutlass.const_expr(not FRAG):
            cute.arch.sync_threads()  # x is consumed: the partials take its place
        for m in cutlass.range_constexpr(0 if FRAG else MT):
            for n in cutlass.range_constexpr(2):
                for h in cutlass.range_constexpr(2):
                    row = 16 * m + group + 8 * h
                    col = 16 * warp + 8 * n + 2 * quarter
                    pair = acc[m * 2 + n, 2 * h], acc[m * 2 + n, 2 * h + 1]
                    words = tuple(float_bits(v) for v in pair)  # type: ignore[assignment]
                    store_shared_words(at(stage, row, col), words)
        if cutlass.const_expr(not (FRAG and DIRECT)):
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
        # each owner's rows, one copy
        for r in cutlass.range_constexpr(0 if (FRAG and DIRECT) else CLUSTER):
            rows = max(0, min(OW, B - r * OW))
            if cutlass.const_expr(rows > 0):  # noqa: SIM102
                if tid == r:
                    copy_s2cluster(
                        red.iterator + part * OW * 128,
                        at(stage, r * OW, 0),
                        bar_red,
                        r,
                        size=rows * 512,
                    )
        token = head * CLUSTER + part
        # the key insert, beside the reduction and the owned rows
        if (warp == 7) & (token < B):
            key = projected, self.key, norm_w, norm_b, cache, slots, token, key_eps
            insert_key(*key, self.mx, lane)
        wait(bar_red)
        cute.arch.cluster_arrive_relaxed()  # the copies into this CTA have landed
        # The owned rows: one per warp, 4 columns per lane (the head's 128).
        for local in range(warp, own, 8):
            b = part * OW + local
            sums = [
                load_words(
                    red.iterator + (r * OW + local) * 128 + 4 * lane,
                    count=4,
                    shared=True,
                    result_type=Float32,
                    word_type="f32",
                )
                for r in range(CLUSTER)
            ]
            values = [
                Float32(BFloat16(((sums[0][i] + sums[1][i]) + sums[2][i]) + sums[3][i]))
                for i in range(4)
            ]
            if cutlass.const_expr(is_fp4_cache(cache)):  # MXFP4 (index.py)
                quantize_fp4_query(
                    values,
                    4,
                    at(q_out, b, 0, 0),
                    head,
                    lane,
                    lane,
                    Q_REPL,
                    B * HEADS * DIM,
                )
                if lane == 0:
                    for rc in cutlass.range_constexpr(Q_REPL):
                        w_out[rc * B + b, head] = BFloat16(wv * Float32(FP4_WEIGHT))
            else:
                self.fp8_head(values, projected, q_out, w_out, b, head, lane)
        cute.arch.cluster_wait()  # no CTA exits while a peer may read or write it

    @cute.jit
    def fp8_head(self, values, projected, q_out, w_out, b, head, lane):
        """FP8 of one head's 4 columns per lane (a power-of-two head scale) and its
        folded head weight."""
        amax = Float32(1e-10)
        for i in cutlass.range_constexpr(4):
            amax = cute.arch.fmax(amax, abs(values[i]))
        for shift in cutlass.range_constexpr(4, -1, -1):
            amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, 1 << shift))
        scale = pow2_ceil(amax / Float32(448))  # amax >= 1e-10
        inverse = Float32(1) / scale
        word = pack_fp8(tuple(values[i] * inverse for i in range(4)))
        store_words(at(q_out, b, head, 4 * lane), (word,))
        if lane == 0:
            wv = Float32(projected[b, self.weight + head])
            fold = (wv * scale) * Float32((HEADS * DIM) ** -0.5)
            w_out[b, head] = BFloat16(fold)
