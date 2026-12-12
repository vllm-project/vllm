# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Seven-CTA cluster AttnRes: one cluster per token, 1024 hidden columns per CTA.

The delta is a tensor (read after the PDL wait) or `slots` Lamport mailbox slots
summed in slot order, rounded to BF16 and re-armed. The final boundary rounds the
mixture to BF16 before its RMSNorm. Prefix and saved blocks must be complete at launch.
With `precomputed` the saved-block statistics (`statistics`: logits, softmax maximum
and exponent sum, FP32 mixture) come in as arguments 9-10, stored by an earlier kernel
with the same arithmetic (`oproj.consumer`), so the kernel starts at the delta.

The statistics take the dev branch's forms, for bitwise parity with it:
every reciprocal RMS as `rstd` (fma(sum_sq, 1 / 7168, eps), then rsqrt), and at the
final boundary the mixture as fma(alpha / s, mixture, ep / s * new).
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64

from ..common import mx_rows
from ..common.mailbox import poll, poll_warp, rearm
from ..common.primitives import (
    add_rn,
    alloc,
    at,
    bf16,
    bf16x2,
    bits_float,
    dot,
    fma,
    group_barrier,
    launch,
    load_f32x4,
    load_words,
    multicast_words,
    no_neg_zero,
    push_float,
    scatter_reduce,
    store_words,
    wait,
    zeros,
)


@cute.jit
def round_pair(t, row: cutlass.Constexpr, j: cutlass.Constexpr):
    word = bf16x2(t[row, 2 * j], t[row, 2 * j + 1])
    t[row, 2 * j], t[row, 2 * j + 1] = bf16(word, 0), bf16(word, 1)


@cute.jit
def unpack(words, out, row: cutlass.Constexpr):
    for i in cutlass.range_constexpr(8):
        out[row, i] = bf16(words[i // 2], i % 2)


def block_ptr(blocks, token, block, col):
    """`&blocks[token, block, col]` from the tensor's strides."""
    return blocks.iterator + token * blocks.stride[0] + block * blocks.stride[1] + col


@cute.jit
def rstd(sum_sq, eps):
    """Reciprocal RMS of a 7168-wide row from its sum of squares: the dev branch's
    (the dev branch's attn_res/kernel.py) form, restored for bitwise parity with it
    (not `primitives.attn_res_rstd`'s div.approx / rsqrt.approx form)."""
    return cute.math.rsqrt(fma(sum_sq, Float32(1 / 7168), eps), fastmath=True)


@cute.jit
def dot8(a, ar: cutlass.Constexpr, b, br: cutlass.Constexpr):
    return dot((a[ar, i] for i in range(8)), (b[br, i] for i in range(8)), Float32(0))


@cute.jit
def arm_exchanges(bars, counts):
    """Thread 0 arms barrier `r` for `counts[r]` FP32 pushes from each of 7 CTAs."""
    if cute.arch.thread_idx()[0] == 0:
        for r, count in enumerate(counts):
            if cutlass.const_expr(count > 0):
                cute.arch.mbarrier_init(bars.iterator + r, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(bars.iterator + r, 28 * count)
        cute.arch.mbarrier_init_fence()


# Shared memory of one ClusterAttnRes CTA (`setup`'s buffers). The in-projections
# that follow an AttnRes (the Rubin tensor-memory split-K GEMMs `SplitKTmemGemm` /
# `SplitKTmemGemm64`, and the KDA heads KdaHeadWide / KdaHeadVerify) load their
# weights beside its CTAs (carve-out 100): BESIDE_SMEM is the largest request (a KB
# multiple) that fits beside one AttnRes CTA in an SM's 228 KB, with the driver's 1 KB
# per CTA for each; they assert it where they size themselves. One byte more and their
# clusters wait for the AttnRes CTAs to exit (KdaHeadVerify at 225 KB: +1.5 us per KDA
# layer at 16 ranks).
SMEM_BYTES = 64 * 4 + 3 * 112 * 4 + 3 * 16 * 4 + 3 * 8
BESIDE_SMEM = (228 * 1024 - 2 * 1024 - SMEM_BYTES) // 1024 * 1024


class ClusterAttnRes:
    """`final`: the last AttnRes, normalized by the backbone norm. `precomputed`:
    the first two trailing arguments are the statistics' FP32 mixture [rows, 7168]
    and (maximum, exponent sum) [rows, 2], read instead of running `pre`.
    `sanitize`: multi-slot sums map -0 to +0 after rounding, as the framework
    all-reduce they replace does (the Rubin dense ring)."""

    def __init__(
        self, nb, *, slots=1, has_delta=True, write=-1, final=False,
        precomputed=False, sanitize=False, stores_first=False, spread_push=False,
        poll_warp=False, min_blocks=0, out_mc=False, out_mx=None, delta_parts=0,
        warp_push=False, rearm=False, parts_v8=False,
    ):  # fmt: skip
        # `parts_v8` (`sp_fused.PARTS_V8`): `sum_parts` reads each split's 8 FP32
        # columns as one 32-byte load instead of two 16-byte ones. The two-load form
        # touches every 32-byte L2 sector twice (the loads bypass L1), so the all-SM
        # burst after the PDL wait moves ~2x the partials' bytes out of L2. Same words,
        # same summation order: bitwise.
        self.parts_v8 = parts_v8
        # `rearm` (`moe.front.WS_XPOLL`): two trailing arguments (address, 16-byte
        # words): at entry the grid re-arms that many words of the previous MoE layer's
        # Lamport x buffer (its readers, the front GEMM and the shared expert, have
        # completed: this kernel launches behind the MoE tail, which starts after the
        # shared expert's stream joins and after the routing that waits for the front).
        self.rearm = rearm
        # `delta_parts` (slots 0): the delta is the beta-add GEMM's output left as
        # FP32 split-K partials: `post` takes (partials [parts * n, 7168] FP32,
        # residual [n, 7168] BF16) and forms the delta as stock's cuBLAS beta-add does
        # on Rubin (a BF16 output reduce-added into the residual: two roundings,
        # measured bitwise on every element): bf16(bf16(partials summed in split
        # order) + residual).
        assert not (delta_parts and slots), (delta_parts, slots)
        self.delta_parts = delta_parts
        # `out_mc` (row-sharded AttnRes, M >= 256, `attn_res.sharded`): the output
        # row (and the aux rows) go to every rank's Lamport all-gather row row0 + token
        # at the trailing multicast address (the aux args are multicast addresses too)
        # instead of `output` (-0 halves made +0: the sentinel's word).
        self.out_mc = out_mc
        # `out_mx` ("publish" / "store"): the normed output row goes out as MXFP8
        # (`common.mx_rows`: FP8 data [rows, 7168] + F8_128x4 E8M0 scales) instead
        # of BF16: "publish" multicasts it into every rank's Lamport MXFP8 box row
        # row0 + token (output = (data mc, row0, scale mc)), "store" writes BF16
        # `output` and also its MXFP8 row token locally (output = (tensor, data
        # address, scale address)).
        self.out_mx = out_mx
        # `poll_warp` (Rubin): the delta's Lamport poll exits by a warp vote
        # (`common.mailbox.poll_warp`), so the exchange's shuffles that follow do not
        # wait for per-lane poll loops to reconverge. Same words.
        self.poll_warp = poll_warp
        # `min_blocks`: launch bound (CTAs per SM) that caps the registers per thread
        # at 64 K / (128 x min_blocks), so a variant keeps its register allocation and
        # the in-projection CTAs that load beside it stay co-resident. Same code.
        self.min_blocks = min_blocks
        self.nb, self.slots, self.has_delta = nb, slots, has_delta
        self.write, self.final, self.sanitize = write, final, sanitize
        self.precomputed = precomputed
        self.stores_first = stores_first
        # `spread_push`: the exchange's 7 x count DSMEM pushes come from 7 x count
        # threads (one each) instead of count threads pushing to every peer.
        self.spread_push = spread_push
        # `warp_push` (Rubin): after the exchanges that follow the delta landing
        # (post statistics, final norm) every warp forms the totals itself from the
        # peers' values and shuffles them to its lanes (`exchange_warps`), so the
        # totals barrier is not on the output path. The same sums in the same order:
        # bitwise. (Pushing each warp's partial instead of the CTA sum, which would
        # also drop the barrier before the pushes, measured slower: 4x the DSMEM
        # pushes cost +0.06 us/call at 8 rows and +0.25-0.48 at 64, 1 GPU.)
        self.warp_push = warp_push
        self.npre = 2 * nb
        self.npost = (2 if final else 4) if nb else 1
        self.kpre = 1 << max(self.npre - 1, 0).bit_length()
        self.kpost = 1 << max(self.npost - 1, 0).bit_length()

    @cute.jit
    def __call__(self, *args):
        if cutlass.const_expr(self.min_blocks > 0):
            grid, bound = (7, args[1].shape[0], 1), self.min_blocks
            launch(self.kernel, args, grid, 128, 7, min_blocks_per_mp=bound)
        else:
            launch(self.kernel, args, (7, args[1].shape[0], 1), 128, 7)

    @cute.jit
    def exchange(
        self,
        values,
        count: cutlass.Constexpr,
        kpad: cutlass.Constexpr,
        bufs,
        r,
        ids,
        group: cutlass.Constexpr[int] = 0,
    ):
        """Cluster-sum `count` per-thread partials into round `r`'s total row;
        `group`: the 128-thread group running it (its named barrier)."""
        wb, peer_buf, total, bars = bufs
        peer_buf, total, bar = peer_buf[r, None], total[r, None], bars.iterator + r
        rank, _, tid = ids
        lane, warp = tid % 32, tid // 32
        reduced, index = scatter_reduce(values, lane, kpad)
        if (lane & (32 // kpad - 1)) == 0 and index < count:
            wb[warp * 16 + index] = reduced
        group_barrier(group)
        if cutlass.const_expr(self.spread_push):
            if tid < 7 * count:
                i, peer = tid % count, tid // count
                value = (wb[i] + wb[16 + i]) + (wb[32 + i] + wb[48 + i])
                push_float(peer_buf.iterator + rank * 16 + i, value, bar, peer)
        elif tid < count:
            value = (wb[tid] + wb[16 + tid]) + (wb[32 + tid] + wb[48 + tid])
            for peer in cutlass.range_constexpr(7):
                push_float(peer_buf.iterator + rank * 16 + tid, value, bar, Int32(peer))
        wait(bar)
        if tid < count:
            sums = [Float32(0), Float32(0)]
            for peer in cutlass.range_constexpr(7):
                sums[peer % 2] += peer_buf[peer * 16 + tid]
            total[tid] = sums[0] + sums[1]
        group_barrier(group)

    @cute.jit
    def exchange_warps(
        self, values, count: cutlass.Constexpr, kpad: cutlass.Constexpr, bufs, r, ids
    ):
        """`exchange` (`warp_push`) returning the `count` totals in every
        thread's registers: lanes < count of each warp sum the peers' values (the same
        two alternating accumulators) and shuffle them, instead of threads < count
        storing them for a CTA barrier."""
        wb, peer_buf, _, bars = bufs
        peer_buf, bar = peer_buf[r, None], bars.iterator + r
        rank, _, tid = ids
        lane, warp = tid % 32, tid // 32
        reduced, index = scatter_reduce(values, lane, kpad)
        if (lane & (32 // kpad - 1)) == 0 and index < count:
            wb[warp * 16 + index] = reduced
        group_barrier(0)
        if tid < 7 * count:
            i, peer = tid % count, tid // count
            value = (wb[i] + wb[16 + i]) + (wb[32 + i] + wb[48 + i])
            push_float(peer_buf.iterator + rank * 16 + i, value, bar, peer)
        wait(bar)
        mine = Float32(0)
        if lane < count:
            sums = [Float32(0), Float32(0)]
            for p in cutlass.range_constexpr(7):
                sums[p % 2] += peer_buf[p * 16 + lane]
            mine = sums[0] + sums[1]
        totals = cute.make_rmem_tensor(count, Float32)
        for k in cutlass.range_constexpr(count):
            totals[k] = cute.arch.shuffle_sync(mine, k)
        return totals

    @cute.kernel
    def kernel(self, args):
        delta, prefix, blocks, norm, query, out_norm, output, eps, out_eps = args[0:9]
        rank, token, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        bufs = self.setup(cutlass.utils.SmemAllocator())
        cute.arch.cluster_arrive_relaxed()
        cute.arch.griddepcontrol_launch_dependents()
        extra = args[9:]
        if cutlass.const_expr(self.rearm):
            where, words = extra[-2], extra[-1]
            extra = extra[:-2]
            step = prefix.shape[0] * 7 * 128
            sentinel = (Uint32(0x80000000),) * 4
            for v in cutlass.range((token * 7 + rank) * 128 + tid, words, step):
                store_words(where + Int64(v) * 16, sentinel, scope="gpu")
        state = self.state()
        rows, ids = (prefix, blocks, norm, query, out_norm), (rank, token, tid)
        if cutlass.const_expr(self.precomputed):
            self.load_statistics(state, extra[0], extra[1], ids)
            extra = extra[2:]
            cute.arch.cluster_wait()
        else:
            self.pre(state, bufs, rows, eps, ids)
        if cutlass.const_expr(self.out_mc):
            output, extra = extra[-2:], extra[:-2]  # (multicast address, row0)
        self.post(state, bufs, delta, rows, output, eps, out_eps, ids, extra)
        cute.arch.griddepcontrol_wait()

    def state(self):
        """Carried from pre() to post(); the rest reloads so a GEMM can run between."""
        return cute.make_rmem_tensor((1, 8), Float32), cute.make_rmem_tensor(2, Float32)

    @cute.jit
    def setup(self, smem):  # SMEM_BYTES
        warp_buf = alloc(smem, Float32, 64)
        peer_buf = alloc(smem, Float32, (3, 112))
        total = alloc(smem, Float32, (3, 16))
        bars = alloc(smem, Uint64, 3, 8)
        npre = 0 if self.precomputed else self.npre
        arm_exchanges(bars, (npre, self.npost, int(self.final)))
        return warp_buf, peer_buf, total, bars

    @cute.jit
    def pre(self, state, bufs, rows, eps: Float32, ids):
        """Inputs complete at launch, then the saved-block statistics exchange."""
        prefix, blocks, norm, query, out_norm = rows
        rank, token, tid = ids
        # Rows: saved blocks, combined weight, gamma, old prefix, new prefix.
        v = cute.make_rmem_tensor((self.nb + 4, 8), Float32)
        col = (rank * 128 + tid) * 8
        for source in cutlass.range_constexpr(self.nb):
            words = load_words(
                block_ptr(blocks, token, source, col), count=4, mutable=True
            )
            unpack(words, v, source)
        self.weights(v, norm, query, col)
        cute.arch.cluster_wait()
        self.statistics(state, bufs, v, eps, ids)

    @cute.jit
    def statistics(
        self,
        state,
        bufs,
        v,
        eps: Float32,
        ids,
        block=None,
        group: cutlass.Constexpr[int] = 0,
    ):
        """The saved-block statistics (one cluster exchange) into `state`. Block
        `source` is row `source` of `v`, or the (tensor, row) `block(source)`
        returns; row `nb` of `v` is the combined weight. `group`: the 128-thread
        group running it."""
        total = bufs[2]
        mixture, scal = state
        W = self.nb
        maximum, exp_sum = Float32(0), Float32(0)
        mixture.fill(0)
        if cutlass.const_expr(self.nb > 0):
            values = zeros(self.kpre, Float32)
            for source in cutlass.range_constexpr(self.nb):
                if cutlass.const_expr(block is None):
                    t, r = v, source
                else:
                    t, r = block(source)
                values[source] = dot8(t, r, t, r)
                values[self.nb + source] = dot8(t, r, v, W)
            self.exchange(values, self.npre, self.kpre, bufs, 0, ids, group)
            logits = cute.make_rmem_tensor(self.nb, Float32)
            for b in cutlass.range_constexpr(self.nb):
                logits[b] = total[0, self.nb + b] * rstd(total[0, b], eps)
            maximum = logits[0]
            for source in cutlass.range_constexpr(1, self.nb):
                maximum = cute.arch.fmax(maximum, logits[source])
            for source in cutlass.range_constexpr(self.nb):
                e = cute.math.exp(logits[source] - maximum, fastmath=True)
                exp_sum += e
                if cutlass.const_expr(block is None):
                    t, r = v, source
                else:
                    t, r = block(source)
                for i in cutlass.range_constexpr(8):
                    mixture[0, i] = fma(e, t[r, i], mixture[0, i])
        scal[0], scal[1] = maximum, exp_sum

    @cute.jit
    def load_statistics(self, state, mix, scal, ids):
        """`statistics` of this thread's columns, stored by an earlier kernel."""
        mixture, sc = state
        rank, token, tid = ids
        col = (rank * 128 + tid) * 8
        for half in cutlass.range_constexpr(2):
            values = load_f32x4(at(mix, token, col + 4 * half), mutable=True)
            for i in cutlass.range_constexpr(4):
                mixture[0, 4 * half + i] = values[i]
        pair = load_words(
            at(scal, token, 0), mutable=True, result_type=Float32, word_type="f32"
        )
        sc[0], sc[1] = pair[0], pair[1]

    @cute.jit
    def weights(self, v, norm, query, col):
        if cutlass.const_expr(self.nb > 0):
            nw = load_words(norm.iterator + col, count=4)
            qw = load_words(query.iterator + col, count=4)
            for i in cutlass.range_constexpr(8):
                v[self.nb, i] = bf16(nw[i // 2], i % 2) * bf16(qw[i // 2], i % 2)

    @cute.jit
    def store_rows(self, row, prefix, blocks, aux, token, col, row0=None):
        """The updated prefix row (and its `aux` copies and saved block)."""
        store_words(at(prefix, token, col), row)
        for stream_out in aux:
            if cutlass.const_expr(self.out_mc):
                offset = Int64((row0 + token) * 7168 + col) * 2
                multicast_words(stream_out + offset, tuple(no_neg_zero(w) for w in row))
            else:
                store_words(at(stream_out, token, col), row)
        if cutlass.const_expr(self.write >= 0):
            store_words(block_ptr(blocks, token, self.write, col), row)

    @cute.jit
    def sum_parts(self, delta, token, col, cur):
        """cur[0, :8] = bf16(bf16(partials summed in split order) + residual) at
        (token, col)."""
        parts, residual = delta
        n = parts.shape[0] // self.delta_parts  # the partials' row pitch (>= rows)
        if cutlass.const_expr(self.parts_v8):
            for p in cutlass.range_constexpr(self.delta_parts):
                words = load_words(at(parts, p * n + token, col), count=8, mutable=True)
                for i in cutlass.range_constexpr(8):
                    if cutlass.const_expr(p == 0):
                        cur[0, i] = bits_float(words[i])
                    else:
                        cur[0, i] = cur[0, i] + bits_float(words[i])
        else:
            for p in cutlass.range_constexpr(self.delta_parts):
                for h in cutlass.range_constexpr(2):
                    words = load_words(
                        at(parts, p * n + token, col + 4 * h), count=4, mutable=True
                    )
                    for i in cutlass.range_constexpr(4):
                        if cutlass.const_expr(p == 0):
                            cur[0, 4 * h + i] = bits_float(words[i])
                        else:
                            cur[0, 4 * h + i] = cur[0, 4 * h + i] + bits_float(words[i])
        for j in cutlass.range_constexpr(4):  # the GEMM's BF16 output
            round_pair(cur, 0, j)
        res = cute.make_rmem_tensor((1, 8), Float32)
        unpack(load_words(at(residual, token, col), count=4, mutable=True), res, 0)
        for i in cutlass.range_constexpr(8):
            cur[0, i] = cur[0, i] + res[0, i]
        for j in cutlass.range_constexpr(4):  # + the residual, rounded again
            round_pair(cur, 0, j)

    @cute.jit
    def post(
        self, state, bufs, delta, rows, output, eps: Float32, out_eps: Float32, ids, aux
    ):
        """Add the delta, update prefix (and its `aux` copy) and saved block, write
        the normalized output."""
        prefix, blocks, norm, query, out_norm = rows
        rank, token, tid = ids
        warp_buf, peer_buf, total, bars = bufs
        mixture, scal = state
        maximum, exp_sum = scal[0], scal[1]
        v = cute.make_rmem_tensor((self.nb + 4, 8), Float32)
        col = (rank * 128 + tid) * 8
        W, G, OLD, NEW = self.nb, self.nb + 1, self.nb + 2, self.nb + 3
        self.weights(v, norm, query, col)
        unpack(load_words(out_norm.iterator + col, count=4), v, G)
        if cutlass.const_expr(self.has_delta):
            unpack(load_words(at(prefix, token, col), count=4, mutable=True), v, OLD)
        cur = cute.make_rmem_tensor((1, 8), Float32)
        if cutlass.const_expr(self.slots == 0):
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.delta_parts > 0):
                self.sum_parts(delta, token, col, cur)
            else:
                unpack(load_words(at(delta, token, col), count=4, mutable=True), cur, 0)
        else:
            cur.fill(0)
            base = delta.iterator + token * 7168 + col
            if cutlass.const_expr(self.poll_warp):
                got = poll_warp(base, delta.shape[1] * 7168, self.slots)
            else:
                got = poll(base, delta.shape[1] * 7168, self.slots)
            for slot in cutlass.range_constexpr(self.slots):
                part = cute.make_rmem_tensor((1, 8), Float32)
                unpack(tuple(got[slot, k] for k in range(4)), part, 0)
                for i in cutlass.range_constexpr(8):
                    cur[0, i] = cur[0, i] + part[0, i]
            if cutlass.const_expr(self.slots > 1):
                for j in cutlass.range_constexpr(4):  # all-reduce output boundary
                    round_pair(cur, 0, j)
            if cutlass.const_expr(self.slots > 1 and self.sanitize):
                # No negative zero, as the framework all-reduce returns (-0 + 0 = +0).
                for i in cutlass.range_constexpr(8):
                    cur[0, i] = add_rn(cur[0, i], Float32(0))
        words = cute.make_rmem_tensor(4, Uint32)
        for j in cutlass.range_constexpr(4):
            lo, hi = cur[0, 2 * j], cur[0, 2 * j + 1]
            if cutlass.const_expr(self.has_delta):
                lo, hi = v[OLD, 2 * j] + lo, v[OLD, 2 * j + 1] + hi
            words[j] = bf16x2(lo, hi)
        unpack(words, v, NEW)
        values = zeros(self.kpost, Float32)
        values[0] = dot8(v, NEW, v, NEW)
        if cutlass.const_expr(self.nb > 0):
            values[1] = dot8(v, NEW, v, W)
            if cutlass.const_expr(not self.final):
                values[2] = dot8(mixture, 0, v, NEW)
                values[3] = dot8(mixture, 0, mixture, 0)
        row = (words[0], words[1], words[2], words[3])
        row0 = output[1] if cutlass.const_expr(self.out_mc) else None
        if cutlass.const_expr(self.out_mx == "publish"):
            row0 = output[1]
        if cutlass.const_expr(self.stores_first):
            self.store_rows(row, prefix, blocks, aux, token, col, row0)
        if cutlass.const_expr(self.warp_push):
            t1 = self.exchange_warps(values, self.npost, self.kpost, bufs, 1, ids)
        else:
            self.exchange(values, self.npost, self.kpost, bufs, 1, ids)
            t1 = total[1, None]
        if cutlass.const_expr(not self.stores_first):
            self.store_rows(row, prefix, blocks, aux, token, col, row0)
        result = cute.make_rmem_tensor((1, 8), Float32)
        if cutlass.const_expr(self.nb == 0):
            scale = rstd(t1[0], out_eps)
            for i in cutlass.range_constexpr(8):
                result[0, i] = v[NEW, i] * scale * v[G, i]
        else:
            ss, dot = t1[0], t1[1]
            logit = dot * rstd(ss, eps)
            top = cute.arch.fmax(maximum, logit)
            alpha = cute.math.exp(maximum - top, fastmath=True)
            ep = cute.math.exp(logit - top, fastmath=True)
            denominator = fma(alpha, exp_sum, ep)
            if cutlass.const_expr(self.final):
                inverse = Float32(1) / denominator
                for j in cutlass.range_constexpr(4):
                    for i in (2 * j, 2 * j + 1):
                        result[0, i] = fma(
                            alpha * inverse, mixture[0, i], ep * inverse * v[NEW, i]
                        )
                    round_pair(result, 0, j)
                fin = cute.make_rmem_tensor(1, Float32)
                fin[0] = dot8(result, 0, result, 0)
                if cutlass.const_expr(self.warp_push):
                    t2 = self.exchange_warps(fin, 1, 1, bufs, 2, ids)
                else:
                    self.exchange(fin, 1, 1, bufs, 2, ids)
                    t2 = total[2, None]
                scale = rstd(t2[0], out_eps)
                for i in cutlass.range_constexpr(8):
                    result[0, i] = result[0, i] * scale * v[G, i]
            else:
                a2, t3 = alpha * alpha, t1[3]
                ae2 = Float32(2) * alpha * ep
                quad = fma(a2, t3, fma(ae2, t1[2], ep * ep * ss))
                scale = rstd(quad, out_eps * denominator * denominator)
                ca, cp = alpha * scale, ep * scale
                for i in cutlass.range_constexpr(8):
                    result[0, i] = fma(ca, mixture[0, i], cp * v[NEW, i]) * v[G, i]
        for j in cutlass.range_constexpr(4):
            words[j] = bf16x2(result[0, 2 * j], result[0, 2 * j + 1])
        if cutlass.const_expr(self.out_mx is not None):
            rounded = cute.make_rmem_tensor((1, 8), Float32)
            unpack(words, rounded, 0)
            values = tuple(rounded[0, i] for i in range(8))
            if cutlass.const_expr(self.out_mx == "publish"):
                mc, row0, smc = output
                mx_rows.publish(values, mc, smc, row0 + token, col, 7168)
            else:
                out, data, scale = output
                store_words(at(out, token, col), tuple(words[j] for j in range(4)))
                mx_rows.store(values, data, scale, token, col, 7168)
        elif cutlass.const_expr(self.out_mc):
            mc, row0 = output
            offset = Int64((row0 + token) * 7168 + col) * 2
            multicast_words(mc + offset, tuple(no_neg_zero(words[j]) for j in range(4)))
        else:
            store_words(at(output, token, col), tuple(words[j] for j in range(4)))
        if cutlass.const_expr(self.slots > 0):
            # Re-arm the mailbox fragments only now: sentinel stores between the
            # Lamport poll and the exchange slowed the CTA's other pollers.
            base = delta.iterator + token * 7168 + col
            for slot in cutlass.range_constexpr(self.slots):
                rearm(base + slot * delta.shape[1] * 7168)
