# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501, SIM102
"""OprojFused with the default kernel's arithmetic and a different data movement (TP16,
B = 8).

Same CTAs (112 x 512 threads, clusters of 8), warps, MMA chains, K-part order,
all-reduce association and AttnRes as
the default kernel (producer.OprojProducer + consumer.OprojConsumer); what changes is
how data gets there:

- x: after the PDL wait each CTA of a cluster bulk-copies one token row of x (1536 B)
and multicasts it into all 8
  CTAs' shared memory (padded rows), instead of every warp reading the same rows from
  global memory. Everything that
  does not read x (the inactive CTAs' cluster wait, arming the x barrier, the copy's
  addresses) happens before the
  wait, so only the copy issue follows it: each cluster's x waits for all 8 rows, one of
  them an inactive CTA's
  (rank 7 / producer-only).
- MMA: the same mma.sync chains, with the x block j + 1 loaded while block j multiplies
(side-effecting asm keeps the
  order).
- weights: a re-laid-out copy (relayout) so every warp load reads 512 contiguous bytes
(each thread gets exactly the
  registers the default loads give it); the early CTAs prefetch the weights of the last
  `late` clusters.
- publish: the K-part reduction reads the partials token-major. Independent FP32
components use paired adds in both
  the MMA-chain tree and K-part reduction, preserving each component's operation order.
- post: the default arithmetic with independent rank-group hand-offs, so group 0 can add
ready group sums while a
  later group is still polling. Groups 1..3 publish their four-slot sums with a
  per-thread shared-memory release
  flag. Group 0 takes group g's sum in the default order: from the flag if it is set,
  otherwise by polling group g's
  four fragments itself (the same words summed the same way) until either they have all
  landed or the flag appears.
  Group g stays the only re-armer of its fragments; a re-armed one reads as the
  sentinel, so group 0 then leaves
  through the flag. Each output warp computes its own copy of the final four totals,
  preserving the peer chains and
  four-warp tree without a shared-total CTA barrier. Group 0's warps join (128-thread
  barrier) after their exchange
  pushes, so the dependent grid is released only once all four have pushed.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Constexpr, Float32, Int32, Int64, Uint16, Uint32

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.mailbox import rearm
import vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.watchdog as wd
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    add_rn,
    alloc,
    asm,
    at,
    attn_res_rstd,
    bits_float,
    float_bits,
    fma,
    launch,
    load_vector,
    multicast_words,
    named_barrier,
    pack_pair,
    prefetch_bytes,
    push_float,
    smem_words,
    store_shared_words,
    store_words,
    unpack_bf16,
    wait,
    zeros,
)

from .consumer import OprojConsumer, dot8, mul_rn, pair_op, reduce_scatter, two
from .producer import OprojProducer, pack8

CTAS, THREADS, CLUSTER = 112, 512, 8
X_STRIDE = 400  # words per padded x row in shared memory (1536 B + 64 B of padding)
CTA_WEIGHTS = 64 * 768  # BF16 weights per CTA


def relayout(weight):
    """[7168, 768] -> flat [CTA 112, warp 16, load 12, lane 32, 8]: load i = 2 j + r of
    lane (group, part) in warp
    (tile, kq) holds weight[64 c + 16 tile + 8 r + group, 192 kq + 32 j + 8 part : +8]
    (the default register
    tiles)."""
    v = weight.view(CTAS, 4, 2, 8, 4, 6, 4, 8)  # c, tile, r, group, kq, j, part, e
    return v.permute(0, 1, 4, 5, 2, 3, 6, 7).contiguous().view(-1)


@asm((Uint32,) * 4)
def poll_load(pointer):
    """One 16-byte poll load of a mailbox fragment: the default kernel's ld.volatile,
    side-effecting."""
    return (
        "ld.volatile.global.v4.b32 {$0,$1,$2,$3},[$4];",
        "=r,=r,=r,=r,l,~{memory}",
        (pointer,),
    )


@asm((Float32,) * 4)
def mma_ordered(a, b, c):
    """The default m16n8k16 BF16 mma.sync (`primitives.mma(bf16=True)`), as a
    side-effecting asm so that the x loads
    stay interleaved with the MMAs."""
    code = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    code += "{$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};"
    return code, "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", (*a, *b, *c)


@asm()
def copy_multicast(dst, src, barrier, size, mask):
    """Bulk copy global -> the same shared offset of every CTA in `mask`, completing on
    each one's `barrier`."""
    code = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
    code += "[$0], [$1], $3, [$2], $4;"
    return code, "r,l,r,r,h,~{memory}", (dst, src, barrier, Int32(size), Uint16(mask))


@asm(Int32)
def load_flag(pointer):
    """Acquire-load of a hand-off flag in this CTA's shared memory."""
    return "ld.acquire.cta.shared::cta.u32 $0, [$1];", "=r,r,~{memory}", (pointer,)


@asm()
def store_flag(pointer, value):
    """Release-store of a hand-off flag: the group's partial sums stored before it are
    visible to an acquirer."""
    return (
        "st.release.cta.shared::cta.u32 [$0], $1;",
        "r,r,~{memory}",
        (pointer, Int32(value)),
    )


class FastProducer(OprojProducer):
    def __init__(self, *, late=2):
        super().__init__(768, staged_blocks=0)
        assert (
            self.parts == 4
            and self.kblocks == 6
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
            # elements, multiple of 8
            chunk: Constexpr = CLUSTER * self.late * CTA_WEIGHTS // early
            if cta < early:
                prefetch_bytes(
                    w2.iterator + early * CTA_WEIGHTS + cta * chunk, chunk * 2
                )

    @cute.jit
    def load_weight_fast(self, w2, cta):
        """The default `load_weight` registers (wr[j, 0, r, :]) from the re-laid-out
        copy."""
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        wr = cute.make_rmem_tensor((self.kblocks, 1, 2, 4), Uint32)
        base = ((cta * 16 + warp) * 12 * 32 + lane) * 8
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
        (2 j + half) % 4 accumulates
        the MMA of K block j, half `half`, in j order from zero; x block j + 1 is
        loaded before block j's MMAs."""
        acc = cute.make_rmem_tensor((1, 1, self.chains, 4), Float32)
        acc.fill(0)
        xb = [None] * self.kblocks
        xb[0] = smem_words(xsm.iterator + group * X_STRIDE + kofs // 2)
        for j in cutlass.range_constexpr(self.kblocks):
            if cutlass.const_expr(j + 1 < self.kblocks):
                xb[j + 1] = smem_words(
                    xsm.iterator + group * X_STRIDE + (kofs + (j + 1) * 32) // 2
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
        """The default four-chain tree, pairing independent components in add.rn.f32x2."""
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
    def publish_fast(self, args, red, cta):
        """The default non-grouped publish (same sums, same packing), lanes token-major."""
        _, _, mailbox, mc, slot = args[:5]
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
            offset = cute.crd2idx((slot, token, out_col), mailbox.layout)
            multicast_words(mc + Int64(offset) * 2, words)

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
        # Nothing below reads x before the PDL wait. Peers' x barriers must be
        # initialized before the multicast:
        # active CTAs' warp 0 waited on the cluster barrier in `pre`; the others wait
        # here, before the PDL wait, as
        # a whole warp. Arming this CTA's barrier and the copy's addresses do not depend
        # on x either, so after the
        # wait tid 0 only issues the copy (each cluster's x waits for all 8 rows, one of
        # them an inactive CTA's).
        if warp == 0:
            if not active:
                cute.arch.cluster_wait()
        dst = xsm.iterator + rank * X_STRIDE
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
        self.publish_fast(args, red, cta)


class FastConsumer(OprojConsumer):
    """The default four-group, one-shot arithmetic with independent hand-offs and
    warp-local final totals."""

    def __init__(self, nb, *, has_delta=True, ahead=False):
        super().__init__(nb, has_delta=has_delta, ahead=ahead)
        assert self.groups == 4 and not self.ordered and not self.twoshot
        self.tree = "smem" if self.npost == 4 else "shfl"

    @cute.jit
    def warp_tree(self, partial, buf, warp, lane):
        """`reduce_scatter(partial, 4, lane)` through shared memory: lane l returns
        component l // 8 summed over the
        warp's 32 lanes in the butterfly's order (pairs differing in lane bit 4, then 3,
        2, 1, 0; every pairwise add
        is commutative, so one lane computes exactly the value every butterfly lane
        ends with)."""
        for c in cutlass.range_constexpr(4):
            buf[warp, c, lane] = partial[c]
        cute.arch.sync_warp()
        c = lane // 8
        v = []
        for k in cutlass.range_constexpr(8):
            words = smem_words(at(buf, warp, c, 4 * k))
            for e in cutlass.range_constexpr(4):
                v.append(bits_float(words[e]))
        for half in (16, 8, 4, 2, 1):
            v = [add_rn(v[i], v[i + half]) for i in range(half)]
        return v[0], c

    @cute.jit
    def poll_sum_tight(self, mailbox, token, h, first, count: Constexpr[int]):
        """The default `poll_sum` result (same words, same FP32 order) from a
        branch-free loop: every round reloads
        all `count` fragments (landed ones keep their final value until this thread
        re-arms them) and leaves once no
        word of any of them is the sentinel."""
        raw = cute.make_rmem_tensor((count, 4), Uint32)
        ready = Int32(0)
        wd_t44 = wd.start()
        while ready == 0:
            for r in cutlass.range_constexpr(count):
                words = poll_load(at(mailbox, first + r, token, h))
                for j in cutlass.range_constexpr(4):
                    raw[r, j] = words[j]
            bad = Uint32(0)
            for r in cutlass.range_constexpr(count):
                for j in cutlass.range_constexpr(4):
                    bad = bad | Uint32(raw[r, j] == Uint32(0x80000000))
            ready = Int32(bad == Uint32(0))
            wd.check(wd_t44, "oproj.fused.poll", src=first, seen=raw[0, 0], address=wd.addr(at(mailbox, first, token, h)))
        wd.passed("oproj.fused.poll")
        values = cute.make_rmem_tensor(8, Float32)
        for j in cutlass.range_constexpr(4):
            pair = unpack_bf16(raw[0, j])
            for r in cutlass.range_constexpr(1, count):
                pair = pair_op(pair, unpack_bf16(raw[r, j]))
            values[2 * j], values[2 * j + 1] = pair[0], pair[1]
        return values

    @cute.jit
    def take_group(
        self, mailbox, token, h, first, flags, parts, other: Constexpr[int], tid
    ):
        """Group `other + 1`'s default-order four-slot sum (poll_sum_tight's values):
        from that group's hand-off once
        its flag is set, or from this thread's own polls of the same four fragments if
        they all land first (the
        same words summed in the same order: the same bits). Only the owning group
        re-arms its fragments; a
        fragment it has re-armed reads as the sentinel here, so this thread then
        leaves through the flag."""
        values = cute.make_rmem_tensor(8, Float32)
        raw = cute.make_rmem_tensor((4, 4), Uint32)
        flag = flags.iterator + other * 128 + tid
        own = Int32(0)
        done = load_flag(flag)
        wd_t45 = wd.start()
        while done == 0:
            for r in cutlass.range_constexpr(4):
                words = poll_load(at(mailbox, first + r, token, h))
                for j in cutlass.range_constexpr(4):
                    raw[r, j] = words[j]
            handed = load_flag(flag)
            bad = Uint32(0)
            for r in cutlass.range_constexpr(4):
                for j in cutlass.range_constexpr(4):
                    bad = bad | Uint32(raw[r, j] == Uint32(0x80000000))
            own = Int32(bad == Uint32(0))
            done = own | handed
            wd.check(wd_t45, "oproj.fused.poll_handed", src=other, seen=raw[0, 0], want=done, address=wd.addr(flag))
        wd.passed("oproj.fused.poll_handed")
        if own != 0:
            for j in cutlass.range_constexpr(4):
                pair = unpack_bf16(raw[0, j])
                for r in cutlass.range_constexpr(1, 4):
                    pair = pair_op(pair, unpack_bf16(raw[r, j]))
                values[2 * j], values[2 * j + 1] = pair[0], pair[1]
        else:
            for half in cutlass.range_constexpr(2):
                words = smem_words(at(parts, other, half, tid, 0))
                for i in cutlass.range_constexpr(4):
                    values[half * 4 + i] = bits_float(words[i])
        return values

    @cute.jit
    def post_fast(self, args, state, block_mix, rank, token, tree, flags):
        mailbox, prefix, _, _, _, _, output, _, _, eps, out_eps = args[:11]
        _, _, _, post, total, bars, parts, pf = state
        mix, maximum, exponent_sum, qpart = block_mix
        thread, _, _ = cute.arch.thread_idx()
        group, tid = thread // 128, thread % 128
        warp, lane = tid // 32, tid % 32
        h = (rank * 128 + tid) * 8
        S: Constexpr = 4
        if group > 0:
            first = group * S
            values = self.poll_sum_tight(mailbox, token, h, first, S)
            for half in cutlass.range_constexpr(2):
                words = tuple(float_bits(values[half * 4 + i]) for i in range(4))
                store_shared_words(at(parts, group - 1, half, tid, 0), words)
            store_flag(flags.iterator + (group - 1) * 128 + tid, 1)
            for r in cutlass.range_constexpr(S):
                rearm(at(mailbox, first + r, token, h))
        else:
            if cutlass.const_expr(self.has_delta):
                old = self.fragment(pf, 3, tid)
            if cutlass.const_expr(self.nb > 0):
                weight = self.combined_weight(pf, tid)
            attn = self.poll_sum_tight(mailbox, token, h, 0, S)
            # Acquire each group immediately before its additions, in the default order.
            # Earlier additions can
            # overlap a later group's polling; all ranks and fragment arrival orders use
            # the same path.
            for other in cutlass.range_constexpr(3):
                taken = self.take_group(
                    mailbox, token, h, (other + 1) * S, flags, parts, other, tid
                )
                for k in cutlass.range_constexpr(4):
                    attn[2 * k], attn[2 * k + 1] = pair_op(two(attn, k), two(taken, k))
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
            # group 0's warps do not meet at a hand-off barrier: release dependents once
            # all four warps pushed
            named_barrier(2, 128)
            cute.arch.griddepcontrol_launch_dependents()
            words = pack8(prefix_value)
            store_words(at(prefix, token, h), words)
            for r in cutlass.range_constexpr(S):
                rearm(at(mailbox, r, token, h))
            self.wait_exchange(bars.iterator + 1)
            # The completed exchange barrier makes every peer's post values visible to
            # each warp, so no
            # cross-warp communication is needed for these replicated totals. Lanes (w,
            # component)
            # keep the default seven-peer chain, then the same (w0+w1)+(w2+w3) tree.
            # Whole warps execute the shuffles, including duplicate lanes 16..31.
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
                # The stock fused output norm: rsqrt(acc^2 / 7168 + eps * s * s).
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


class FastFused:
    def __init__(self, nb, *, has_delta=True, ahead=False, late=2):
        self.producer = FastProducer(late=late)
        self.consumer = FastConsumer(nb, has_delta=has_delta, ahead=ahead)

    @cute.jit
    def __call__(self, *args):
        if cutlass.const_expr(args[0].shape[0] != 8):
            raise ValueError("FastFused is the TP16 B8 schedule")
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
        x, w2, rows = args[0], args[1], (args[2], *args[5:])
        rank, cluster, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        cta = cluster * CLUSTER + rank
        active = (cluster < x.shape[0]) & (rank < 7)
        if tid == 0:
            self.producer.prefetch_late(w2, cta)
        state = self.consumer.allocate()
        smem = self.producer.allocate(x.shape[0])
        xalloc = cutlass.utils.SmemAllocator()
        xsm = alloc(xalloc, Uint32, CLUSTER * X_STRIDE, 128)
        xbar = alloc(xalloc, cutlass.Uint64, 1, 8)
        # FastConsumer.warp_tree (padded rows)
        tree = alloc(xalloc, Float32, (4, 4, 36), 16)
        # FastConsumer hand-off flags: row g - 1 for group g (row 3 unused)
        flags = alloc(xalloc, Int32, (4, 128), 16)
        if tid < 512:
            # ordered before every hand-off by the setup sync below
            flags[tid // 128, tid % 128] = Int32(0)
        if tid == 0:
            # fenced by setup's mbarrier_init_fence
            cute.arch.mbarrier_init(xbar.iterator, 1)
        self.consumer.setup(state[5])
        cute.arch.sync_threads()
        group0 = active & (tid < 128)
        if group0:
            self.consumer.prefetch(rows, state[7], rank, cluster)
        if cutlass.const_expr(self.consumer.ahead is not None):  # noqa: SIM102
            # Before the weight loads, so that the statistics' live registers do not
            # overlap the weights' (as the
            # default kernel).
            if active & (tid >= 128) & (tid < 256):
                self.consumer.statistics_ahead(state, rank, cluster, rows[11:16])
        weights = self.producer.load_weight_fast(w2, cta)
        mix = zeros(8, Float32)
        maximum, exponent_sum, qpart = Float32(0), Float32(0), Float32(0)
        if group0:
            maximum, exponent_sum, qpart = self.consumer.pre(state, rank, rows[9], mix)
        self.producer.compute_fast(args, smem, weights, cta, rank, active, (xsm, xbar))
        if active:
            block_mix = (mix, maximum, exponent_sum, qpart)
            self.consumer.post_fast(rows, state, block_mix, rank, cluster, tree, flags)
