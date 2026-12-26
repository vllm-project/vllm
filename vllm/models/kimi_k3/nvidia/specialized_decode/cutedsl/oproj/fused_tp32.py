# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501, SIM102
"""FastFused32: the TP32 B8 o-projection + two-shot (reduce-scatter, all-gather)
all-reduce + AttnRes in ONE kernel, with the arithmetic of the TP32 default pair
(`producer.OprojProducer(384, twoshot=True)` then `consumer.OprojConsumer(twoshot=True)`,
groups 1) bit for bit and `fused_tp16.FastFused`'s data movement:

- producer (every CTA, 112 x 512 threads, clusters of 8): K 384 = 3 heads, weights in
  registers from a re-laid-out copy, x multicast into the cluster's shared memory after
  the PDL wait, the default MMA chains / K-part order (`FastProducer`'s arithmetic at
  3 K blocks per warp); each rank partial chunk (8 columns, BF16, "latent" rounding) is
  pushed to its owner's receive slot [rank] (`common.twoshot.push`, peer stores).
- owner reduce (the 56 producer-only CTAs: rank 7 of clusters 0-7 and clusters 8-13,
  4 threads each = 8 tokens x 28 owned chunks): `common.twoshot.reduce` (32 slots summed
  in FP32 in rank order, rounded once, multicast into every rank's gather row; slots
  re-armed), as the default consumer's owner threads do.
- post (clusters 0-7 = tokens, ranks 0-6, group 0 = 128 threads): poll this rank's
  gather row (one slot), then `FastConsumer`'s AttnRes post (the default arithmetic with
  warp-local final totals); the gather fragment is re-armed after reading.

Default pair vs this kernel: one launch and one PDL edge fewer, the owner reduce no longer
waits on a second grid's placement, and the producer's K is half of TP16's.

N-generic (k31-gb300 FF48): `FastFused32(nb, tp=, k=)` also runs TP48 in the O32 owner
layout (`common.owners`: ranks 0..31 own 224 columns, ranks >= 32 own none and never
reduce; K 256 = 2 heads, 2 K blocks per warp; 48 receive slots per owned chunk). At
tp 32 / k 384 with the default knobs every compile-time value is today's (same code).
Owner forms (`K31_FF_OWNER`): "tight" (`reduce_tight`, today's TP32 default) or "wide"
(`owner_wide`: one poll warp per owner CTA, all loads issued before any check, warp-
uniform retry, CTA barrier, SMEM stage, rank-order FP32 sum: the same words, order and
rounding; lanes_design C, the TP48 default). Timing knobs (bitwise): K31_FF_POLL_GPU=1
(owner + gather polls ld.relaxed.gpu instead of ld.volatile), K31_FF32_OWNER_DELAY_NS
("kda:1000,dsa:2000": a globaltimer spin before the owner multicast, kill-test arms)."""

import cutlass
import cutlass.cute as cute
import os

from cutlass import Constexpr, Float32, Int32, Int64, Uint32

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.mailbox import rearm
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    add_rn,
    alloc,
    asm,
    at,
    float_bits,
    store_relaxed,
    attn_res_rstd,
    bits_float,
    fma,
    launch,
    load_vector,
    multicast_words,
    named_barrier,
    pack_pair,
    prefetch_bytes,
    push_float,
    smem_words,
    store_words,
    unpack_bf16,
    wait,
    zeros,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.twoshot import (
    push,
    reduce,
)

from ..common.owners import owners as owner_count
from ..common.owners import shard as owner_shard
from ..common.primitives import load_words, store_shared_words
from .consumer import dot8, mul_rn, pair_op, reduce_scatter, two
from .fused_tp16 import FastConsumer, copy_multicast, mma_ordered, poll_load
from .producer import OprojProducer, pack8

CTAS, THREADS, CLUSTER = 112, 512, 8
# K31_TP32_OPROJ_TIGHT (default 1): batched owner-reduce poll (reduce_tight); 0 = common.twoshot.reduce.
TIGHT = os.environ.get("K31_TP32_OPROJ_TIGHT", "1") != "0"
# K31_TP32_OPROJ_NVLS (default 0; NVLS32 lane prototype): AR_A reduce-scatter leg through the NVSwitch.
# Each rank stores its BF16-rounded partial chunk WIDENED to FP32 (same summands) into its LOCAL
# multicast-backed buffer `part` [cap, 7168] FP32 (NaN-armed); the owner pulls the 32-rank sum with
# multimem.ld_reduce.add.v4.f32 (retried while any lane is NaN), rounds it once ("latent"), multicasts
# it into the gather row as today, and re-arms its chunk on every rank with one multicast NaN store.
# The `peers` argument then carries (part local base, part multicast address) of this layer parity.
# Switch FP32 sum = RN32(exact sum) (NVLS32 FP64 gate): bitwise = the rank-order sum unless the
# partials' exponent spread makes the rank-order FP32 sum inexact (then closer to exact).
# K31_TP32_OPROJ_NVLS_ALLOC=1 builds both forms (allocates the partial buffers); K31_TP32_OPROJ_NVLS is then read
# per call at capture time (per-case A/B in one process).
NVLS_ALLOC = os.environ.get("K31_TP32_OPROJ_NVLS_ALLOC", "0") == "1" or os.environ.get("K31_TP32_OPROJ_NVLS", "0") == "1"
TP, N, K, B = 32, 7168, 384, 8  # TP32 defaults (prepared_tp32 / drafter import these)
W = N // TP  # owned columns per rank (224)
# K31_FF_OWNER: "" = default "wide" (one poll warp per owner CTA; TP32 and TP48), "tight" = reduce_tight (pre-FF48 TP32).
OWNER_FORM = os.environ.get("K31_FF_OWNER", "")
POLL_GPU = os.environ.get("K31_FF_POLL_GPU", "0") == "1"
OWNER_BARRIER = 15  # named barrier of the wide owner's poll warp (FastConsumer uses 1-4)


def owner_form(tp):
    form = OWNER_FORM or "wide"  # FF48 in-step (BASE 8, ff48_w1/w2): wide -0.12..-0.13 ms/step at TP32, bitwise
    assert form in ("tight", "wide"), form
    return form


def early_trig_kinds():
    """DSATAIL-1 K31_FF_EARLY_TRIG = "dsa" (DEFAULT, DSATAIL-3 12-12 fd_c1: -0.036 ms/step bitwise) | "" or "0" (off) | "kda" |
    "kda,dsa" | "1" (all; KILLED: KDA co-residency tax): layer kinds whose FastFused32 triggers its dependents after the
    producer phase. Read per compile (capture time)."""
    v = os.environ.get("K31_FF_EARLY_TRIG", "dsa").strip()
    return {"kda", "dsa"} if v == "1" else {x.strip() for x in v.split(",") if x.strip() and x.strip() != "0"}


def owner_delays():
    """K31_FF32_OWNER_DELAY_NS="kda:1000,dsa:2000" -> {"kda": 1000, "dsa": 2000}."""
    out = {}
    for item in os.environ.get("K31_FF32_OWNER_DELAY_NS", "").split(","):
        if item.strip():
            kind, ns = item.split(":")
            out[kind.strip()] = int(ns)
    return out


class Geom:
    """Compile-time geometry of one (TP, K): at (32, 384) the module constants below."""

    def __init__(self, tp=TP, k=K):
        assert k % 128 == 0 and N % CTAS == 0, (tp, k)
        self.tp, self.k = tp, k
        self.owners = owner_count(tp)
        self.w = owner_shard(tp, N)
        self.kblocks = k // (32 * 4)
        self.x_stride = k // 2 + 16
        self.cta_weights = 64 * k
        self.items = B * (self.w // 8)
        self.idle_ctas = CTAS - B * (CLUSTER - 1)
        self.per_idle = self.items // self.idle_ctas
        assert self.items == self.idle_ctas * self.per_idle and self.per_idle <= 32

KBLOCKS = K // (32 * 4)  # 3 K blocks of 32 per warp (4 K parts)
X_STRIDE = K // 2 + 16  # words per padded x row in shared memory (768 B + 64 B of padding)
CTA_WEIGHTS = 64 * K  # BF16 weights per CTA
# Owner-reduce items (token, owned 8-column chunk), dealt 4 per producer-only CTA.
ITEMS = B * (W // 8)
IDLE_CTAS = CTAS - B * (CLUSTER - 1)
PER_IDLE = ITEMS // IDLE_CTAS
assert ITEMS == IDLE_CTAS * PER_IDLE and PER_IDLE <= 32


def relayout(weight):
    k = weight.shape[1]
    kb = k // (32 * 4)
    return _relayout(weight, kb)


def _relayout(weight, kblocks):
    """[7168, 384] -> flat [CTA 112, warp 16, load 6, lane 32, 8]: load i = 2 j + r of
    lane (group, part) in warp (tile, kq) holds weight[64 c + 16 tile + 8 r + group,
    96 kq + 32 j + 8 part : +8] (the default register tiles at K 384)."""
    v = weight.view(CTAS, 4, 2, 8, 4, kblocks, 4, 8)  # c, tile, r, group, kq, j, part, e
    return v.permute(0, 1, 4, 5, 2, 3, 6, 7).contiguous().view(-1)


class FastProducer32(OprojProducer):
    """`fused_tp16.FastProducer` at K 384 (3 K blocks per warp, none staged), publishing
    by the two-shot push."""

    def __init__(self, *, late=2, nvls=False, geom=None):
        geom = geom or Geom()
        super().__init__(geom.k, staged_blocks=0, twoshot=True)
        self.nvls = nvls
        self.xs_words, self.cta_weights = geom.x_stride, geom.cta_weights
        assert (
            self.parts == 4
            and self.kblocks == geom.kblocks
            and self.chains == 4
            and self.rows == 1
        )
        self.late = late

    @cute.jit
    def prefetch_late(self, w2, cta):
        """CTAs [0, 112 - 8 late) each prefetch a slice of the last `late` clusters'
        weights."""
        if cutlass.const_expr(self.late > 0):
            early: Constexpr = CTAS - CLUSTER * self.late
            # 16-B multiples (bulk prefetch alignment): K 384 4096 (exact); K 256 2730 -> 2728 (a
            # 192-element tail of the late clusters is left to demand loads).
            chunk: Constexpr = CLUSTER * self.late * self.cta_weights // early // 8 * 8
            if cta < early:
                prefetch_bytes(
                    w2.iterator + early * self.cta_weights + cta * chunk, chunk * 2
                )

    @cute.jit
    def load_weight_fast(self, w2, cta):
        """The default `load_weight` registers (wr[j, 0, r, :]) from the re-laid-out
        copy."""
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        wr = cute.make_rmem_tensor((self.kblocks, 1, 2, 4), Uint32)
        base = ((cta * 16 + warp) * (2 * self.kblocks) * 32 + lane) * 8
        for j in cutlass.range_constexpr(self.kblocks):
            for r in cutlass.range_constexpr(2):
                words = load_vector(
                    w2.iterator + base + (j * 2 + r) * 32 * 8, cache="weight"
                )
                for v in cutlass.range_constexpr(4):
                    wr[j, 0, r, v] = words[v]
        return wr

    @cute.jit
    def multiply_interleaved(self, xsm, wr, group, kofs):
        """The default `multiply` (register weights, rows = 1, one 8-token tile): chain
        (2 j + half) % 4 accumulates the MMA of K block j, half `half`, in j order from
        zero; x block j + 1 is loaded before block j's MMAs."""
        acc = cute.make_rmem_tensor((1, 1, self.chains, 4), Float32)
        acc.fill(0)
        xb = [None] * self.kblocks
        xb[0] = smem_words(xsm.iterator + group * self.xs_words + kofs // 2)
        for j in cutlass.range_constexpr(self.kblocks):
            if cutlass.const_expr(j + 1 < self.kblocks):
                xb[j + 1] = smem_words(
                    xsm.iterator + group * self.xs_words + (kofs + (j + 1) * 32) // 2
                )
            wa = tuple(wr[j, 0, 0, v] for v in range(4))
            wb = tuple(wr[j, 0, 1, v] for v in range(4))
            for half in cutlass.range_constexpr(2):
                chain: Constexpr = (j * 2 + half) % self.chains
                a = (wa[2 * half], wb[2 * half], wa[2 * half + 1], wb[2 * half + 1])
                b = (xb[j][2 * half], xb[j][2 * half + 1])
                c = tuple(acc[0, 0, chain, k] for k in range(4))
                d = mma_ordered(a, b, c)
                for k in cutlass.range_constexpr(4):
                    acc[0, 0, chain, k] = d[k]
        return acc

    @cute.jit
    def store_partials_paired(self, red, acc):
        """The default four-chain tree ((c0 + c1) + (c2 + c3)), independent components
        paired in add.rn.f32x2."""
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        group, part = lane // 4, lane % 4
        tile, kq = warp // self.parts, warp % self.parts
        for half in cutlass.range_constexpr(2):
            v: Constexpr = 2 * half
            chains = [(acc[0, 0, c, v], acc[0, 0, c, v + 1]) for c in range(4)]
            values = pair_op(
                pair_op(chains[0], chains[1]), pair_op(chains[2], chains[3])
            )
            for i in cutlass.range_constexpr(2):
                red[0, tile, kq, 2 * part + i, group + half * 8] = values[i]

    @cute.jit
    def publish_push(self, args, red, cta):
        """The default publish sums (K parts in order, "latent" packing), lanes
        token-major, each 8-column chunk pushed to its owner's receive slot [rank]."""
        _, _, recv, peers, me = args[:5]
        tid, _, _ = cute.arch.thread_idx()
        if tid < 64:
            token, out_half, row_tile = tid % 8, tid // 8 % 2, tid // 16
            reduced = cute.make_rmem_tensor(8, Float32)
            for i in cutlass.range_constexpr(2):
                column = out_half * 8 + i * 4
                words = smem_words(at(red, 0, row_tile, 0, token, column))
                vals = [bits_float(w) for w in words]
                for q in cutlass.range_constexpr(1, self.parts):
                    words = smem_words(at(red, 0, row_tile, q, token, column))
                    nxt = []
                    for j in cutlass.range_constexpr(2):
                        pair = pair_op(
                            (vals[2 * j], vals[2 * j + 1]),
                            (bits_float(words[2 * j]), bits_float(words[2 * j + 1])),
                        )
                        nxt.extend(pair)
                    vals = nxt
                for v in cutlass.range_constexpr(4):
                    reduced[i * 4 + v] = vals[v]
            words = pack8(reduced, "latent")
            out_col = (cta * 4 + row_tile) * 16 + out_half * 8
            if cutlass.const_expr(self.nvls):
                wide = []
                for j in cutlass.range_constexpr(4):
                    lo, hi = unpack_bf16(words[j])
                    wide.extend((float_bits(lo), float_bits(hi)))
                dst = Int64(peers[0]) + Int64(token * N + out_col) * 4
                store_relaxed(dst, tuple(wide[0:4]))  # read by the owners' ld_reduce
                store_relaxed(dst + Int64(16), tuple(wide[4:8]))
            else:
                push(recv, peers, me, token, out_col, words)

    @cute.jit
    def compute_fast(self, args, smem, wr, cta, rank, active, xt):
        x = args[0]
        red, _, _ = smem
        xsm, xbar = xt
        M: Constexpr = x.shape[0]
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        group, part = lane // 4, lane % 4
        kofs = warp % self.parts * self.kblocks * 32 + part * 8
        # As FastProducer.compute_fast: peers' x barriers are initialized before the
        # multicast (the active CTAs' warp 0 waited on the cluster barrier in `pre`).
        if warp == 0:
            if not active:
                cute.arch.cluster_wait()
        dst = xsm.iterator + rank * self.xs_words
        src = at(x, rank, 0)
        if tid == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(xbar.iterator, M * self.k * 2)
        cute.arch.griddepcontrol_wait()
        if tid == 0:
            copy_multicast(dst, src, xbar.iterator, self.k * 2, (1 << CLUSTER) - 1)
        wait(xbar.iterator, 0, scope="cta")
        acc = self.multiply_interleaved(xsm, wr, group, kofs)
        self.store_partials_paired(red, acc)
        cute.arch.sync_threads()
        self.publish_push(args, red, cta)


class FastConsumer32(FastConsumer):
    """`FastConsumer`'s post with the all-reduce result read from the two-shot gather row
    (one slot): the default twoshot consumer's arithmetic (its one-slot `poll_sum` is
    the fragment's own values)."""

    poll_gpu = False  # FF48: K31_FF_POLL_GPU (set per instance by FastFused32)

    @cute.jit
    def poll_sum_tight(self, mailbox, token, h, first, count: Constexpr[int]):
        """`FastConsumer.poll_sum_tight`, or (poll_gpu) the same loop with
        ld.relaxed.gpu polls: same words, same sums."""
        if cutlass.const_expr(not self.poll_gpu):
            return FastConsumer.poll_sum_tight(self, mailbox, token, h, first, count)
        raw = cute.make_rmem_tensor((count, 4), Uint32)
        ready = Int32(0)
        while ready == 0:
            for r in cutlass.range_constexpr(count):
                words = poll_gpu_load(at(mailbox, first + r, token, h))
                for j in cutlass.range_constexpr(4):
                    raw[r, j] = words[j]
            bad = Uint32(0)
            for r in cutlass.range_constexpr(count):
                for j in cutlass.range_constexpr(4):
                    bad = bad | Uint32(raw[r, j] == Uint32(0x80000000))
            ready = Int32(bad == Uint32(0))
        values = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            pair = unpack_bf16(raw[0, j])
            for r in cutlass.range_constexpr(1, count):
                pair = pair_op(pair, unpack_bf16(raw[r, j]))
            values[2 * j], values[2 * j + 1] = pair[0], pair[1]
        return values

    @cute.jit
    def post_gather(self, args, state, block_mix, rank, token, tree):
        gather, prefix, _, _, _, _, output, _, _, eps, out_eps = args[:11]
        _, _, _, post, total, bars, parts, pf = state
        mix, maximum, exponent_sum, qpart = block_mix
        thread, _, _ = cute.arch.thread_idx()
        tid = thread % 128
        warp, lane = tid // 32, tid % 32
        h = (rank * 128 + tid) * 8
        if thread < 128:
            if cutlass.const_expr(self.has_delta):
                old = self.fragment(pf, 3, tid)
            if cutlass.const_expr(self.nb > 0):
                weight = self.combined_weight(pf, tid)
            attn = self.poll_sum_tight(gather, token, h, 0, 1)
            prefix_value = cute.make_rmem_tensor(8, Float32)
            for j in cutlass.range_constexpr(4):
                rounded = unpack_bf16(pack_pair(*two(attn, j)))
                if cutlass.const_expr(self.has_delta):
                    rounded = pair_op(two(old, j), rounded)
                    rounded = unpack_bf16(pack_pair(rounded[0], rounded[1]))
                prefix_value[2 * j], prefix_value[2 * j + 1] = rounded[0], rounded[1]
            partial = cute.make_rmem_tensor(self.npost, Float32)
            if cutlass.const_expr(self.nb > 0):
                partial[0], partial[1] = dot8(mix, prefix_value), qpart
                partial[2] = dot8(prefix_value, prefix_value)
                partial[3] = dot8(prefix_value, weight)
            else:
                partial[0] = dot8(prefix_value, prefix_value)
            if cutlass.const_expr(self.tree == "smem"):
                summed, idx = self.warp_tree(partial, tree, warp, lane)
            else:
                idx = reduce_scatter(partial, self.npost, lane)
                summed = partial[0]
            if idx < self.npost:
                for peer in range(lane & (32 // self.npost - 1), 7, 32 // self.npost):
                    dst = at(post, rank, warp, idx)
                    push_float(dst, summed, bars.iterator + 1, peer)
            named_barrier(2, 128)
            cute.arch.griddepcontrol_launch_dependents()
            store_words(at(prefix, token, h), pack8(prefix_value))
            rearm(at(gather, 0, token, h))
            self.wait_exchange(bars.iterator + 1)
            subtotal = Float32(0)
            for peer in cutlass.range_constexpr(7):
                subtotal = add_rn(
                    subtotal, post[peer, (lane // self.npost) % 4, lane % self.npost]
                )
            subtotal = add_rn(
                subtotal, cute.arch.shuffle_sync_bfly(subtotal, self.npost)
            )
            subtotal = add_rn(
                subtotal, cute.arch.shuffle_sync_bfly(subtotal, 2 * self.npost)
            )
            totals = cute.make_rmem_tensor(self.npost, Float32)
            for component in cutlass.range_constexpr(self.npost):
                totals[component] = cute.arch.shuffle_sync(subtotal, component)
            norm = self.fragment(pf, 2, tid)
            final = cute.make_rmem_tensor(8, Float32)
            if cutlass.const_expr(self.nb > 0):
                lp = mul_rn(totals[3], attn_res_rstd(totals[2], eps))
                mx = max(maximum, lp)
                alpha = cute.math.exp(maximum - mx, fastmath=True)
                ep = cute.math.exp(lp - mx, fastmath=True)
                den = fma(alpha, exponent_sum, ep)
                a2, t1 = mul_rn(alpha, alpha), totals[1]
                ae2 = mul_rn(mul_rn(2.0, alpha), ep)
                quad = fma(
                    a2, t1, fma(ae2, totals[0], mul_rn(mul_rn(ep, ep), totals[2]))
                )
                scale = attn_res_rstd(quad, out_eps, den)
                ca, cp = mul_rn(alpha, scale), mul_rn(ep, scale)
            else:
                cp = attn_res_rstd(totals[0], out_eps)
            for j in cutlass.range_constexpr(4):
                value = pair_op((cp, cp), two(prefix_value, j), op="mul")
                if cutlass.const_expr(self.nb > 0):
                    value = pair_op((ca, ca), two(mix, j), value, op="fma")
                value = pair_op(value, two(norm, j), op="mul")
                final[2 * j], final[2 * j + 1] = value[0], value[1]
            store_words(at(output, token, h), pack8(final))


@cute.jit
def reduce_tight(recv, gather, gather_mc, rank, token, column):
    """`common.twoshot.reduce` (same words, same FP32 rank-order sum, rounding, multicast,
    re-arm) with a batched poll: every pass reloads all TP slots back to back (landed
    slots keep their value until this thread re-arms them) and tests them afterwards, so
    a pass costs one round trip instead of one per pending slot."""
    tp: Constexpr = recv.shape[0]
    local = column - rank * recv.shape[2]
    raw = cute.make_rmem_tensor((tp, 4), Uint32)
    ready = Int32(0)
    while ready == 0:
        for slot in cutlass.range_constexpr(tp):
            words = poll_load(at(recv, slot, token, local))
            for j in cutlass.range_constexpr(4):
                raw[slot, j] = words[j]
        bad = Uint32(0)
        for slot in cutlass.range_constexpr(tp):
            for j in cutlass.range_constexpr(4):
                bad = bad | Uint32(raw[slot, j] == Uint32(0x80000000))
        ready = Int32(bad == Uint32(0))
    values = cute.make_rmem_tensor(8, Float32)
    for j in cutlass.range_constexpr(4):
        low, high = unpack_bf16(raw[0, j])
        for slot in cutlass.range_constexpr(1, tp):
            a, b = unpack_bf16(raw[slot, j])
            low, high = add_rn(low, a), add_rn(high, b)
        values[2 * j], values[2 * j + 1] = low, high
    words = tuple(
        pack_pair(values[2 * j], values[2 * j + 1], policy="latent") for j in range(4)
    )
    offset = cute.crd2idx((0, token, column), gather.layout)
    multicast_words(gather_mc + Int64(offset) * 2, words)
    for slot in cutlass.range_constexpr(tp):
        rearm(at(recv, slot, token, local))


def poll_gpu_load(pointer):
    """One 16-byte poll load at gpu scope (ld.relaxed.gpu; poll_load is ld.volatile =
    relaxed.sys, facts row 864)."""
    return load_words(pointer, count=4, scope="gpu")


@asm(Int64)
def globaltimer():
    return "mov.u64 $0,%globaltimer;", "=l,~{memory}", ()


@asm(Uint32)
def warp_any(flag):
    """1 on every lane if any lane's `flag` is nonzero (vote.sync.any, full warp)."""
    return (
        "{ .reg .pred p, q; setp.ne.u32 p, $1, 0; vote.sync.any.pred q, p, 0xffffffff;"
        " selp.u32 $0, 1, 0, q; }",
        "=r,r",
        (Uint32(flag),),
    )


@cute.jit
def spin_ns(ns: Constexpr[int]):
    """Kill-test delay arm: spin `ns` on %globaltimer (no data touched)."""
    if cutlass.const_expr(ns > 0):
        t0 = globaltimer()
        while globaltimer() - t0 < Int64(ns):
            pass


@cute.jit
def reduce_tight_x(recv, gather, gather_mc, rank, token, column, delay_ns: Constexpr[int], gpu: Constexpr[bool]):
    """`reduce_tight` (same words, sum, rounding, multicast, re-arm) with the FF48 timing
    knobs: `gpu` polls at gpu scope, `delay_ns` spins before the multicast."""
    tp: Constexpr = recv.shape[0]
    local = column - rank * recv.shape[2]
    raw = cute.make_rmem_tensor((tp, 4), Uint32)
    ready = Int32(0)
    while ready == 0:
        for slot in cutlass.range_constexpr(tp):
            if cutlass.const_expr(gpu):
                words = poll_gpu_load(at(recv, slot, token, local))
            else:
                words = poll_load(at(recv, slot, token, local))
            for j in cutlass.range_constexpr(4):
                raw[slot, j] = words[j]
        bad = Uint32(0)
        for slot in cutlass.range_constexpr(tp):
            for j in cutlass.range_constexpr(4):
                bad = bad | Uint32(raw[slot, j] == Uint32(0x80000000))
        ready = Int32(bad == Uint32(0))
    values = cute.make_rmem_tensor(8, Float32)
    for j in cutlass.range_constexpr(4):
        low, high = unpack_bf16(raw[0, j])
        for slot in cutlass.range_constexpr(1, tp):
            a, b = unpack_bf16(raw[slot, j])
            low, high = add_rn(low, a), add_rn(high, b)
        values[2 * j], values[2 * j + 1] = low, high
    words = tuple(
        pack_pair(values[2 * j], values[2 * j + 1], policy="latent") for j in range(4)
    )
    spin_ns(delay_ns)
    offset = cute.crd2idx((0, token, column), gather.layout)
    multicast_words(gather_mc + Int64(offset) * 2, words)
    for slot in cutlass.range_constexpr(tp):
        rearm(at(recv, slot, token, local))


@cute.jit
def owner_wide(recv, gather, gather_mc, rank, item0, stage, items: Constexpr[int], delay_ns: Constexpr[int], gpu: Constexpr[bool]):
    """Owner of `items` (token, 8-column chunk) items [item0, item0 + items), N-generic
    (lanes/ara_law_design.md C): warp 0 alone polls. Unit u = slot * items + item, lane l
    takes u = l, l + 32, ... (items TP / 32 units per lane: 4 at TP32, 6 at TP48); every
    load is issued before any check, the retry loop is warp-uniform (vote.any), landed
    words go to SMEM `stage` [item][slot (+1 pad)][4]; a named barrier of the warp
    reconverges it; lane 4 i + j sums word j of item i over slots 0..TP-1 in rank order
    from slot 0's value (reduce_tight's add_rn sequence: same bits), packs it ("latent");
    lane 4 i gathers its item's 4 words and multicasts them; every lane then re-arms its
    own units. Other warps return at once."""
    tp: Constexpr = recv.shape[0]
    width: Constexpr = recv.shape[2]
    chunks: Constexpr = width // 8
    units: Constexpr = items * tp
    per_lane: Constexpr = units // 32
    row: Constexpr = tp * 4 + 4  # words per staged item (one pad slot: items on other banks)
    tid, _, _ = cute.arch.thread_idx()
    lane, warp = tid % 32, tid // 32
    if warp == 0:
        raw = cute.make_rmem_tensor((per_lane, 4), Uint32)
        pending = Uint32(0)
        for k in cutlass.range_constexpr(per_lane):
            u = lane + 32 * k
            item = item0 + u % items
            token, chunk = item // chunks, item % chunks
            if cutlass.const_expr(gpu):
                words = poll_gpu_load(at(recv, u // items, token, chunk * 8))
            else:
                words = poll_load(at(recv, u // items, token, chunk * 8))
            bad = Uint32(0)
            for j in cutlass.range_constexpr(4):
                raw[k, j] = words[j]
                bad = bad | Uint32(words[j] == Uint32(0x80000000))
            pending = pending | (bad << k)
        while warp_any(pending) != Uint32(0):
            again = Uint32(0)
            for k in cutlass.range_constexpr(per_lane):
                if ((pending >> k) & Uint32(1)) != Uint32(0):
                    u = lane + 32 * k
                    item = item0 + u % items
                    token, chunk = item // chunks, item % chunks
                    if cutlass.const_expr(gpu):
                        words = poll_gpu_load(at(recv, u // items, token, chunk * 8))
                    else:
                        words = poll_load(at(recv, u // items, token, chunk * 8))
                    bad = Uint32(0)
                    for j in cutlass.range_constexpr(4):
                        raw[k, j] = words[j]
                        bad = bad | Uint32(words[j] == Uint32(0x80000000))
                    again = again | (bad << k)
            pending = again
        for k in cutlass.range_constexpr(per_lane):
            u = lane + 32 * k
            store_shared_words(
                stage.iterator + (u % items) * row + (u // items) * 4,
                tuple(raw[k, j] for j in range(4)),
            )
        named_barrier(OWNER_BARRIER, 32)  # reconverges the warp (facts 53.13); stage visible
        # Every lane sums (lanes >= 4 items repeat lane % (4 items): branch-free).
        it = (lane % (4 * items)) // 4
        j = lane % 4
        low, high = unpack_bf16(Uint32(stage[it * row + j]))
        for slot in cutlass.range_constexpr(1, tp):
            a, b = unpack_bf16(Uint32(stage[it * row + slot * 4 + j]))
            low, high = add_rn(low, a), add_rn(high, b)
        word = pack_pair(low, high, policy="latent")
        lead = lane - j
        gathered = tuple(Uint32(cute.arch.shuffle_sync(word, lead + q)) for q in range(4))
        spin_ns(delay_ns)
        if (j == 0) & (lane < 4 * items):
            item = item0 + it
            token, chunk = item // chunks, item % chunks
            offset = cute.crd2idx((0, token, rank * width + chunk * 8), gather.layout)
            multicast_words(gather_mc + Int64(offset) * 2, gathered)
        for k in cutlass.range_constexpr(per_lane):
            u = lane + 32 * k
            item = item0 + u % items
            token, chunk = item // chunks, item % chunks
            rearm(at(recv, u // items, token, chunk * 8))


@asm((Float32,) * 4)
def ld_reduce_f32x4(address):
    """multimem.ld_reduce.add.v4.f32 (the switch sums the 32 ranks' FP32 words)."""
    return (
        "multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {$0,$1,$2,$3},[$4];",
        "=f,=f,=f,=f,l,~{memory}",
        (address,),
    )


@cute.jit
def reduce_nvls(part_mc, gather, gather_mc, token, column):
    """Owner of (token, column): pull the switch sum of the 32 ranks' FP32 partial words,
    retry while any lane is NaN (a rank not yet published), round once ("latent"),
    multicast into every gather row, then re-arm the chunk on every rank (NaN)."""
    src = part_mc + Int64(token * N + column) * 4
    values = cute.make_rmem_tensor(8, Float32)
    ready = Int32(0)
    while ready == 0:
        a = ld_reduce_f32x4(src)
        b = ld_reduce_f32x4(src + Int64(16))
        bad = Int32(0)
        for j in cutlass.range_constexpr(4):
            values[j] = a[j]
            values[4 + j] = b[j]
            bad = bad | Int32(a[j] != a[j]) | Int32(b[j] != b[j])
        ready = Int32(bad == Int32(0))
    words = tuple(
        pack_pair(values[2 * j], values[2 * j + 1], policy="latent") for j in range(4)
    )
    offset = cute.crd2idx((0, token, column), gather.layout)
    multicast_words(gather_mc + Int64(offset) * 2, words)
    nan = (Uint32(0xFFFFFFFF),) * 4
    multicast_words(src, nan)  # .v4.f32 multimem.st (no vector .b32 form); bits kept
    multicast_words(src + Int64(16), nan)


class FastFused32:
    """Kernel arguments: x [8, 384], w2 (relayout), recv [TP, cap, 224] (this layer
    parity), owners' receive bases [TP] int64, rank, gather [1, cap, 7168], gather
    multicast address, then the consumer rows (prefix, blocks, norm, query, out_norm,
    out, None, None, eps, out_eps), an unused int64, stream."""

    def __init__(self, nb, *, has_delta=True, late=2, nvls=False, tp=TP, k=K, owner=None, delay_ns=0, poll_gpu=False,
                 early_trig=False):
        self.nvls = nvls
        # DSATAIL-1 (K31_FF_EARLY_TRIG): every CTA also triggers the PDL dependents right after its producer phase
        # (core consumed, o-proj partials pushed), so the front WsGemm launches ~5 us earlier and its 57 KB/CTA weight
        # preload (issued before its griddepcontrol.wait) runs under this kernel's NVLink round instead of after it.
        # Ordering only: the dependents' griddepcontrol.wait still waits for this grid's completion + flush (bitwise).
        self.early_trig = bool(early_trig)
        self.geom = g = Geom(tp, k)
        # The NVLS form's producer writes only the NVLS partials, never recv, and its owner reduces with reduce_nvls:
        # it must never take the wide owner (which polls recv: a hang on every rank). Review of FF48 LAND, 12-11.
        self.owner = "tight" if nvls else (owner or owner_form(tp))
        assert self.owner in ("tight", "wide") and not (nvls and tp != TP)
        assert self.owner == "tight" or (g.per_idle * tp) % 32 == 0
        self.delay_ns, self.poll_gpu = int(delay_ns), bool(poll_gpu)
        self.producer = FastProducer32(late=late, nvls=nvls, geom=g)
        self.consumer = FastConsumer32(nb, has_delta=has_delta, ahead=False)
        self.consumer.poll_gpu = self.poll_gpu

    @cute.jit
    def __call__(self, *args):
        if cutlass.const_expr(args[0].shape[0] != B or args[0].shape[1] != self.geom.k):
            raise ValueError("FastFused32 is the TP32/48 B8 schedule (x [8, K])")
        if cutlass.const_expr(args[2].shape[0] != self.geom.tp or args[2].shape[2] != self.geom.w):
            raise ValueError("FastFused32: recv must be [TP, cap, owner shard]")
        launch(
            self.kernel,
            args,
            (CLUSTER, CTAS // CLUSTER, 1),
            THREADS,
            CLUSTER,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(self, args):
        args = args[:-1]  # the last argument is an unused int64
        x, w2 = args[0], args[1]
        recv, me, gather, gather_mc = args[2], args[4], args[5], args[6]
        rows = (gather, *args[7:])
        rank, cluster, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        cta = cluster * CLUSTER + rank
        active = (cluster < x.shape[0]) & (rank < CLUSTER - 1)
        if tid == 0:
            self.producer.prefetch_late(w2, cta)
        state = self.consumer.allocate()
        smem = self.producer.allocate(x.shape[0])
        xalloc = cutlass.utils.SmemAllocator()
        g = self.geom
        xsm = alloc(xalloc, Uint32, CLUSTER * g.x_stride, 128)
        xbar = alloc(xalloc, cutlass.Uint64, 1, 8)
        tree = alloc(xalloc, Float32, (4, 4, 36), 16)
        stage = None
        if cutlass.const_expr(self.owner == "wide"):
            stage = alloc(xalloc, Uint32, g.per_idle * (g.tp * 4 + 4), 16)
        if tid == 0:
            cute.arch.mbarrier_init(xbar.iterator, 1)
        self.consumer.setup(state[5])
        cute.arch.sync_threads()
        group0 = active & (tid < 128)
        if group0:
            self.consumer.prefetch(rows, state[7], rank, cluster)
        weights = self.producer.load_weight_fast(w2, cta)
        mix = zeros(8, Float32)
        maximum, exponent_sum, qpart = Float32(0), Float32(0), Float32(0)
        if group0:
            maximum, exponent_sum, qpart = self.consumer.pre(state, rank, rows[9], mix)
        self.producer.compute_fast(args, smem, weights, cta, rank, active, (xsm, xbar))
        if cutlass.const_expr(self.early_trig):
            cute.arch.griddepcontrol_launch_dependents()
        if active:
            block_mix = (mix, maximum, exponent_sum, qpart)
            self.consumer.post_gather(rows, state, block_mix, rank, cluster, tree)
        else:
            # Producer-only CTA i (rank 7 of clusters 0-7, then clusters 8-13) owns the
            # reduce of items [per_idle i, per_idle (i + 1)): token, owned chunk. Above 32
            # ranks (O32) ranks >= owners own no columns and skip it.
            idle = cluster
            if cluster >= B:
                idle = B + (cluster - B) * CLUSTER + rank
            if cutlass.const_expr(g.tp > g.owners):
                if me < g.owners:
                    self.owner_phase(args, idle, stage)
            else:
                self.owner_phase(args, idle, stage)

    @cute.jit
    def owner_phase(self, args, idle, stage):
        recv, me, gather, gather_mc = args[2], args[4], args[5], args[6]
        tid, _, _ = cute.arch.thread_idx()
        g = self.geom
        if cutlass.const_expr(self.owner == "wide"):
            owner_wide(recv, gather, gather_mc, me, idle * g.per_idle, stage, g.per_idle, self.delay_ns, self.poll_gpu)
        else:
            if tid < g.per_idle:
                item = idle * g.per_idle + tid
                token, chunk = item // (g.w // 8), item % (g.w // 8)
                column = me * g.w + chunk * 8
                if cutlass.const_expr(self.nvls):
                    reduce_nvls(Int64(args[3][1]), gather, gather_mc, token, column)
                elif cutlass.const_expr(self.delay_ns > 0 or self.poll_gpu):
                    reduce_tight_x(recv, gather, gather_mc, me, token, column, self.delay_ns, self.poll_gpu)
                elif cutlass.const_expr(TIGHT):
                    reduce_tight(recv, gather, gather_mc, me, token, column)
                else:
                    reduce(recv, gather, gather_mc, me, token, column)
