# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed experts of 1-32 decode tokens as one kernel on the TRTLLM-Gen MXFP8
weights as served: GLM-5.4 at TP8 (hidden 6144, intermediate 256 per rank,
256 experts, top-8).

Eight-CTA clusters take the step's distinct routed experts; the T tokens ride
as the UMMA N columns (columns past T are zero or dropped), so each expert's
weights stream from HBM once. Routing runs in the kernel from the FP32 router
logits as TRTLLM-Gen's DeepSeekV3 routing computes it (sigmoid + bias top-8,
ties to the lower expert, weights renormalized and scaled); the distinct
experts in ascending id order are numbered 0..D-1.

GEMM1 (W13 512 rows: 4 row tiles of 64 linear + 64 gate rows): CTA r owns row
tile r // 2 and K half r % 2; the halves meet at the K half 0 CTA over DSMEM.
The owner applies SwiGLU, quantizes its 64 hidden values per token to MXFP8
(per 32, UE8M0 as `mxfp8_quantize`) and sends them with their scales to every
CTA. GEMM2 (W2 6144 rows = 48 tiles, K = 256): CTA r computes tiles 6r..6r+5
and writes each routed token's BF16 row unweighted, in (token, k) order: the
unfinalized output of `trtllm_fp8_block_scale_moe(do_finalize=False)` with an
identity permutation.

Both GEMMs are tcgen05 `kind::mxf8f6f4.block_scale` UMMAs (M 128, K 32) with
the served UE8M0 weight scales copied straight to TMEM (their 128x4 interleave
is the tcgen05 scale layout) and FP32 accumulation, so rows equal TRTLLM-Gen's
except where the fixed order of the two GEMM1 K halves rounds a hidden MXFP8
code differently (a few rows in a thousand; error vs FP64 is stock's).

1-4 tokens (`_MegaMxKernel`, N = 8): every CTA routes all tokens. T <= 2: 8T
clusters, cluster c takes expert c. T >= 3: 15 clusters (all that fit at one
CTA per SM) take experts c, c + 15, ... as slots; the ring streams GEMM1 of
every slot, then GEMM2 of every slot. Each CTA stages its K half of the tokens
once.

5-32 tokens (`_MegaMxManyKernel`, N = 8, 16 or 32): 15 clusters; CTA r routes
tokens r ceil(T/8).. and sends the picks to its peers; cluster c takes experts
c, c + 15, ... in a runtime slot loop with the ring ordered G1(0), G1(1),
G2(0), G1(2), G2(1), ... so a slot's hidden exchange hides under the next
slot's GEMM1. The tokens' K block streams by TMA beside each GEMM1 weight
stage (rows past T zero-filled). Cross-slot buffers (GEMM1 accumulator, hidden
operand and scales) are double-buffered: an owner reuses a hidden buffer once
all 8 CTAs report that slot's GEMM2 done, a K half 1 CTA reuses the owner's
partial buffer once it holds the previous slot's hidden.

The token tensor map must point at the step's activations, whose address
changes per call (and is fixed only inside a CUDA graph). Each launch rebuilds
it in the kernel: every CTA copies the template for T (built once, any base
address) into its own 128-byte slot owned by the `MegaMx`, sets the global
address to the kernel's activation argument (`tensormap.replace`) and releases
it to the tensormap proxy before its producer's first token load. A captured
launch thus carries the graph's activation address and replays need nothing
from the host.

Dependents launch only at exit: the boundary's finalize reads the routing
weights before its PDL wait, so an early trigger would race.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import nvvm
from cutlass.cute.arch import store_async_dsmem

from vllm.model_executor.utils import refill_derived
from vllm.models.common.ops.moe_tail_fusion.primitives import to_cute
from vllm.models.glm_loop.nvidia.ops.cutedsl.host import stream, tensor_maps
from vllm.models.glm_loop.nvidia.ops.cutedsl.primitives import (
    acquire_tensormap_asm,
    alloc,
    asm,
    bits_float,
    copy_bulk,
    copy_g2s,
    copy_s2cluster,
    fence_tmem,
    float_bits,
    load_tma3,
    load_tmem,
    load_words,
    mx_exponent,
    mx_rescale,
    pack_fp8,
    redux,
    release_tmem,
    routing_add,
    routing_sigmoid,
    routing_weight,
    shared_address,
    smem_desc,
    smem_words,
    store_shared_words,
    view,
    wait,
    wait_tmem,
)

TILE = 128
COLS = 8  # UMMA N: the step's tokens, rows past T zero
STAGE = TILE * TILE  # one K128 block of one 128-row weight tile
SF = 512  # its UE8M0 scales (128 x 4, tcgen05 layout)
B_BYTES = COLS * TILE  # one K128 block of the tokens (one 128B swizzle atom)
HIDDEN, INTER, EXPERTS, TOP_K = 6144, 256, 256, 8
NK1 = HIDDEN // TILE  # 48 GEMM1 K blocks
TILES1 = 2 * INTER // TILE  # 4 GEMM1 row tiles
TILES2 = HIDDEN // TILE  # 48 GEMM2 row tiles
NK2 = INTER // TILE  # 2 GEMM2 K blocks
TMEM_COLS = 256
EPI = 2  # first epilogue warp
THREADS = 192


@asm()
def _kblock_mma(d, a, b, sfa, sfa_desc, sfb, accumulate, *, cols=COLS, bstep=2):
    """Elected lane: copy the stage's A scales to TMEM, then four K32
    block-scaled UMMAs (N = `cols`) of one K128 block into `d` (the first
    accumulates iff `accumulate`); the B descriptor advances `bstep` 16-byte
    units per K32 step."""
    # D FP32, A/B E4M3 K-major, UE8M0 scales, M = 128; K32 step k reads byte k
    # of the A and B scale words.
    idesc = (1 << 23) | ((cols >> 3) << 17) | ((TILE >> 4) << 24)
    cp = "tcgen05.cp.cta_group::1.32x128b.warpx4"
    mma = "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale"
    code = [
        "{ .reg .pred e,p0,pt; .reg .b64 xa<4>,xb<4>; .reg .b32 i<4>;",
        *(f"mov.b32 i{k},{idesc | k << 29 | k << 4};" for k in range(4)),
        "elect.sync _|e,0xffffffff; setp.ne.b32 p0,$6,0; setp.eq.b32 pt,0,0;",
        f"@e {cp} [$3],$4;",
    ]
    for k in range(4):
        code.append(f"add.s64 xa{k},$1,{2 * k}; add.s64 xb{k},$2,{bstep * k};")
    for k in range(4):
        code.append(
            f"@e {mma} [$0],xa{k},xb{k},i{k},[$3],[$5],{'p0' if k == 0 else 'pt'};"
        )
    code.append("}")
    operands = (
        Uint32(d), Uint64(a), Uint64(b), Uint32(sfa), Uint64(sfa_desc), Uint32(sfb),
        Uint32(accumulate),
    )  # fmt: skip
    return "\n".join(code), "r,l,l,r,l,r,r,~{memory}", operands


@asm()
def _copy_sf(column, descriptor):
    code = "{ .reg .pred e; elect.sync _|e,0xffffffff; "
    code += "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [$0],$1; }"
    return code, "r,l,~{memory}", (Uint32(column), Uint64(descriptor))


@asm()
def _commit(barrier):
    commit = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
    code = "{ .reg .pred e; elect.sync _|e,0xffffffff; " + f"@e {commit} [$0]; }}"
    return code, "r", (barrier,)


@asm()
def _store_bf16(pointer, value):
    code = "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }"
    return code, "l,f", (pointer, value)


@asm(Uint32, pure=True)
def _popc(value):
    return "popc.b32 $0,$1;", "=r,r", (Uint32(value),)


@asm(Uint32)
def _smem_or(address, value):
    return (
        "atom.shared.or.b32 $0,[$1],$2;",
        "=r,r,r,~{memory}",
        (address, Uint32(value)),
    )


@asm()
def _load_tokens(dst, descriptor, barrier, block):
    """K block `block` of every token (rows past T zero-filled)."""
    code = "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier"
    code += "::complete_tx::bytes [$0],[$1,{0,0,$3}],[$2];"
    return code, "r,l,r,r", (dst, descriptor, barrier, Int32(block))


@asm()
def _point_token_map(slot, template, x):
    """Copy the 128-byte tensor map `template` to `slot`, set its global
    address to `x` and release it to the tensormap proxy."""
    words = [f"{{d{2 * i},d{2 * i + 1}}}" for i in range(8)]
    code = ["{ .reg .b64 d<16>;"]
    code += [f"ld.global.v2.b64 {w},[$1+{16 * i}];" for i, w in enumerate(words)]
    code += [f"st.global.v2.b64 [$0+{16 * i}],{w};" for i, w in enumerate(words)]
    code.append("tensormap.replace.tile.global_address.global.b1024.b64 [$0],$2;")
    code.append("fence.proxy.tensormap::generic.release.gpu; }")
    return "\n".join(code), "l,l,l,~{memory}", (slot, template, x)


@asm()
def _bulk_commit():
    return "cp.async.bulk.commit_group;", "~{memory}", ()


@asm()
def _bulk_wait_read():
    return "cp.async.bulk.wait_group.read 0;", "~{memory}", ()


@cute.jit
def _interleaved_desc(pointer, lbo: cutlass.Constexpr[int]):
    """K-major SWIZZLE_NONE UMMA descriptor: 8-row x 16-byte core matrices,
    `lbo` bytes between K-adjacent ones, 128 bytes between 8-row groups."""
    address = shared_address(pointer)
    value = Uint64((address & 262143) >> 4) | Uint64(1) << 46
    return value | Uint64(lbo >> 4) << 16 | Uint64(128 >> 4) << 32


# Batcher's odd-even merge sort of 8 (19 compare-exchanges).
_SORT8 = (
    (0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (1, 2), (5, 6),
    (0, 4), (3, 7), (1, 5), (2, 6), (1, 4), (3, 6), (2, 4), (3, 5), (3, 4),
)  # fmt: skip


@cute.jit
def _ordered(score):
    """Monotone uint32 key of a float; NaN maps to 0."""
    bits = Uint32(float_bits(score))
    key = ~bits if (bits & Uint32(0x80000000)) != 0 else bits | Uint32(0x80000000)
    return key if score == score else Uint32(0)


class _MegaMxKernel:
    def __init__(
        self, tokens: int, cluster: int, stages: int, scale: float, clusters: int
    ):
        assert 1 <= tokens <= 4 and cluster in (4, 8, 16)
        self.T, self.CL, self.stages, self.scale = tokens, cluster, stages, scale
        self.KS = cluster // 4  # GEMM1 K parts per row tile
        self.KB = NK1 // self.KS  # K blocks per CTA
        self.TPC = TILES2 // cluster  # GEMM2 tiles per CTA
        # P clusters; cluster c takes the distinct experts c, c + P, ... (NE slots).
        self.P = clusters
        self.NE = -(-TOP_K * tokens // self.P)
        NE = self.NE
        self.grid = self.P * cluster
        self.col_acc1 = 0
        self.col_acc2 = NE * COLS
        self.col_sfb1 = -(-NE * COLS * (1 + self.TPC) // 32) * 32
        self.col_sfb2 = self.col_sfb1 + 4 * self.KB
        self.col_sfa = self.col_sfb2 + 4 * NK2 * NE
        assert self.col_acc2 + NE * COLS * self.TPC <= self.col_sfb1
        self.tmem_cols = TMEM_COLS if self.col_sfa + 4 * stages <= TMEM_COLS else 512
        assert self.col_sfa + 4 * stages <= self.tmem_cols
        off = 0

        def take(size, align=16):
            nonlocal off
            off = (off + align - 1) // align * align
            start = off
            off += size
            return start

        self.off_w = take(stages * STAGE, 1024)
        self.off_b1 = take(self.KB * B_BYTES, 1024)
        self.off_b2 = take(NE * NK2 * B_BYTES, 1024)
        self.off_sfa = take(stages * SF, 128)
        # Token j's four scales of K block b at b * 128 + 16 j (the 512-byte
        # copy reads rows 8..31 from the next blocks: unused columns).
        self.off_sfb1 = take(self.KB * 128 + SF, 128)
        self.off_sfb2 = take(NE * NK2 * SF, 128)
        self.off_zero_end = off
        self.off_hsc = take(NE * TILES1 * COLS * 4)
        self.part_bytes = max(self.KS - 1, 1) * TILE * 16
        self.off_part = take(NE * self.part_bytes)
        self.off_stage = take(tokens * 64)
        self.off_expo = take(tokens * 2 * 4)
        self.off_amax = take(4 * COLS * 4)
        self.off_picks = take(tokens * TOP_K * 4)
        self.off_mask = take(8 * 4)
        self.off_logits = take(tokens * EXPERTS * 4, 128)
        self.off_chosen = take(tokens * 32)
        self.bars = 2 * stages + 2 + NE * (3 + self.TPC)
        self.off_bar = take(self.bars * 8, 8)
        self.off_tmem = take(16)
        self.smem = off

    @cute.jit
    def __call__(
        self, maps: cute.Tensor, w13_sf: cute.Tensor, w2_sf: cute.Tensor,
        x: cute.Tensor, xs: cute.Tensor, logits: cute.Tensor, bias: cute.Tensor,
        rows2: cute.Tensor, out: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor,
        st: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(
            maps, w13_sf, w2_sf, x, xs, logits, bias, rows2, out, ids, weights
        ).launch(
            grid=(self.grid, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(self.CL, 1, 1),
            smem=self.smem + 1024,
            stream=st,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self, maps: cute.Tensor, w13_sf: cute.Tensor, w2_sf: cute.Tensor,
        x: cute.Tensor, xs: cute.Tensor, logits: cute.Tensor, bias: cute.Tensor,
        rows2: cute.Tensor, out: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor,
    ):  # fmt: skip
        T, CL, KS, TPC, stages, NE = (self.T, self.CL, self.KS, self.TPC, self.stages,
                                      self.NE)  # fmt: skip
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster = cta // CL
        tile = rank // KS
        part = rank % KS

        sm = alloc(cutlass.utils.SmemAllocator(), Uint8, self.smem, 1024)
        bars = view(sm.iterator, self.off_bar, Uint64, self.bars)
        full = bars.iterator
        empty = full + stages
        b_ready = empty + stages
        slots = b_ready + 1  # per slot: acc1, prt, hrecv, acc2 x TPC
        lbar = slots + NE * (3 + TPC)
        tmem_base = view(sm.iterator, self.off_tmem, Uint32, 1)
        mask = view(sm.iterator, self.off_mask, Uint32, 8)
        picks = view(sm.iterator, self.off_picks, Int32, T * TOP_K)

        offsets = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        for j in cutlass.range_constexpr(8):
            offsets[j] = bias[j * 32 + lane]
        if tid == 0:
            for s in cutlass.range_constexpr(stages):
                cute.arch.mbarrier_init(full + s, 1)
                cute.arch.mbarrier_init(empty + s, 1)
            cute.arch.mbarrier_init(b_ready, 4)
            for i in cutlass.range_constexpr(NE):
                sb = slots + i * (3 + TPC)
                cute.arch.mbarrier_init(sb, 1)
                cute.arch.mbarrier_init(sb + 1, 1)
                cute.arch.mbarrier_init(sb + 2, 1)
                for t in cutlass.range_constexpr(TPC):
                    cute.arch.mbarrier_init(sb + 3 + t, 1)
                if cutlass.const_expr(KS > 1):  # noqa: SIM102
                    if part == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            sb + 1, (KS - 1) * TILE * 16
                        )
                cute.arch.mbarrier_arrive_and_expect_tx(sb + 2, TILES1 * T * 68)
            cute.arch.mbarrier_init(lbar, 1)
            cute.arch.mbarrier_arrive_and_expect_tx(lbar, T * EXPERTS * 4)
            cute.arch.mbarrier_init_fence()
            acquire_tensormap_asm(maps.iterator)
            acquire_tensormap_asm(maps.iterator + 128)
        if warp == 1:
            cute.arch.alloc_tmem(self.tmem_cols, tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
        # Zero the token tiles (rows past T stay zero) and scale rows.
        words = cute.recast_ptr(sm.iterator + self.off_b1, dtype=Uint32)
        chunks = (self.off_zero_end - self.off_b1) // 16
        for i in cutlass.range_constexpr(-(-chunks // THREADS)):
            if i * THREADS + tid < chunks:
                zero = words + (i * THREADS + tid) * 4
                store_shared_words(zero, (Uint32(0),) * 4)
        if tid < 8:
            mask[tid] = Uint32(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.cluster_arrive()
        fence_tmem(before=True)
        cute.arch.sync_threads()
        fence_tmem()
        tmem = tmem_base[0]

        cute.arch.griddepcontrol_wait()
        if tid == 0:
            # One bulk copy of the logits: every CTA reads the same lines.
            copy_g2s(
                sm.iterator + self.off_logits, logits.iterator, T * EXPERTS * 4, lbar
            )
        if warp < T:
            self.route(sm, lbar, offsets, picks, mask, ids, weights, warp, lane, cta)
        cute.arch.sync_threads()
        # Slot i of cluster c takes the (c + i P)-th distinct expert (ascending id).
        exps = cute.make_rmem_tensor(cute.make_layout((NE,)), Int32)
        for i in cutlass.range_constexpr(NE):
            # Lane l owns bit l of every mask word.
            want = cluster + i * self.P
            count = Int32(0)
            found = Uint32(0xFFFFFFFF)
            below = (Uint32(1) << Uint32(lane)) - Uint32(1)
            for w in cutlass.range_constexpr(8):
                m = Uint32(mask[w])
                if ((m >> Uint32(lane)) & Uint32(1)) != 0:  # noqa: SIM102
                    if count + Int32(_popc(m & below)) == want:
                        found = Uint32(w * 32) + Uint32(lane)
                count = count + Int32(_popc(m))
            exps[i] = Int32(redux(found, "min"))
        if exps[0] >= 0:
            self.body(sm, tmem, maps, w13_sf, w2_sf, x, xs, rows2, out, picks,
                      exps, warp, lane, tid, rank, tile, part, full, empty,
                      b_ready, slots)  # fmt: skip
        release_tmem(tmem, self.tmem_cols, warp, 1)

    @cute.jit
    def route(self, sm, lbar, offsets, picks, mask, ids, weights, token, lane, cta):
        """Top-8 of `token` as TRTLLM-Gen's DeepSeekV3 routing: sigmoid (tanh
        form), plus bias, ties to the lower expert; weights = sigmoid
        renormalized and scaled. Lane l holds experts l + 32 j, sorted by
        (key, lower expert) so each round only compares the lane heads."""
        scores = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        keys = cute.make_rmem_tensor(cute.make_layout((8,)), Uint64)
        wait(lbar, 0, scope="cta")
        logits = view(
            sm.iterator, self.off_logits, Float32, (self.T, EXPERTS), (EXPERTS, 1)
        )
        for j in cutlass.range_constexpr(8):
            scores[j] = logits[token, j * 32 + lane]
        for j in cutlass.range_constexpr(8):
            scores[j] = routing_sigmoid(scores[j])
            key = _ordered(routing_add(scores[j], offsets[j]))
            keys[j] = (Uint64(key) << Uint64(32)) | Uint64(~Uint32(j * 32 + lane))
        for a, b in _SORT8:
            ka, kb = keys[a], keys[b]
            sa, sb = scores[a], scores[b]
            swap = kb > ka
            keys[a] = kb if swap else ka
            keys[b] = ka if swap else kb
            scores[a] = sb if swap else sa
            scores[b] = sa if swap else sb
        chosen = view(sm.iterator, self.off_chosen + token * 32, Float32, TOP_K)
        for r in cutlass.range_constexpr(TOP_K):
            head_hi = Uint32(keys[0] >> Uint64(32))
            head_e = ~Uint32(keys[0] & Uint64(0xFFFFFFFF))
            top = redux(head_hi, "max")
            winner = redux(head_e if head_hi == top else Uint32(0xFFFFFFFF), "min")
            if head_e == winner:
                picks[token * TOP_K + r] = Int32(winner)
                chosen[r] = scores[0]
                for i in cutlass.range_constexpr(7):
                    keys[i] = keys[i + 1]
                    scores[i] = scores[i + 1]
                keys[7] = Uint64(0)
        cute.arch.sync_warp()
        my_score = Float32(0.0)
        mine = Int32(0)
        if lane < TOP_K:
            my_score = chosen[lane]
            mine = picks[token * TOP_K + lane]
        total = my_score
        for shift in cutlass.range_constexpr(3):
            total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << shift)
        if lane < TOP_K:
            _smem_or(mask.iterator + mine // 32, Uint32(1) << Uint32(mine % 32))
            if cta == 0:
                w = routing_weight(my_score, total, Float32(self.scale))
                weights[token * TOP_K + lane] = BFloat16(w)
                ids[token * TOP_K + lane] = mine

    @cute.jit
    def active(self, exps):
        na = Int32(0)
        for i in cutlass.range_constexpr(self.NE):
            if exps[i] >= 0:
                na = na + 1
        return na

    @cute.jit
    def body(self, sm, tmem, maps, w13_sf, w2_sf, x, xs, rows2, out, picks, exps,
             warp, lane, tid, rank, tile, part, full, empty, b_ready,
             slots):  # fmt: skip
        KB, TPC, stages, NE = self.KB, self.TPC, self.stages, self.NE
        if warp == 0:
            if cutlass.const_expr(NE == 1):
                if lane == 0:
                    self.produce1(sm, maps, w13_sf, w2_sf, exps[0], rank, tile, part,
                                  full, empty)  # fmt: skip
            elif lane == 0 and exps[1] < 0:
                self.produce1(sm, maps, w13_sf, w2_sf, exps[0], rank, tile, part, full,
                              empty)  # fmt: skip
            elif lane == 0:
                # Ring order: GEMM1 of every slot, then GEMM2 of every slot, so
                # the next slot's GEMM1 streams while this slot's hidden forms.
                for i in cutlass.range_constexpr(NE):
                    expert = exps[i]
                    if expert >= 0:
                        for n0 in cutlass.range(KB, unroll=1):
                            n = i * KB + n0
                            slot = n % stages
                            if n >= stages:
                                wait(empty + slot, ((n // stages) - 1) % 2, scope="cta")
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                full + slot, STAGE + SF
                            )
                            dst = sm.iterator + self.off_w + slot * STAGE
                            sfdst = sm.iterator + self.off_sfa + slot * SF
                            kb = part * KB + n0
                            load_tma3(
                                dst,
                                maps.iterator,
                                full + slot,
                                Int32(expert * (2 * INTER) + tile * TILE),
                                Int32(kb),
                            )
                            src = (
                                w13_sf.iterator
                                + ((Int64(expert) * TILES1 + tile) * NK1 + kb) * SF
                            )
                            copy_bulk(sfdst, src, full + slot, SF)
                na = self.active(exps)
                for i in cutlass.range_constexpr(NE):
                    expert = exps[i]
                    if expert >= 0:
                        for m in cutlass.range(NK2 * TPC, unroll=1):
                            n = na * KB + i * (NK2 * TPC) + m
                            slot = n % stages
                            if n >= stages:
                                wait(empty + slot, ((n // stages) - 1) % 2, scope="cta")
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                full + slot, STAGE + SF
                            )
                            dst = sm.iterator + self.off_w + slot * STAGE
                            sfdst = sm.iterator + self.off_sfa + slot * SF
                            t2 = rank * TPC + m // NK2
                            kb2 = m % NK2
                            load_tma3(
                                dst,
                                maps.iterator + 128,
                                full + slot,
                                Int32(expert * HIDDEN + t2 * TILE),
                                Int32(kb2),
                            )
                            src = (
                                w2_sf.iterator
                                + ((Int64(expert) * TILES2 + t2) * NK2 + kb2) * SF
                            )
                            copy_bulk(sfdst, src, full + slot, SF)
        elif warp == 1:
            self.mma(sm, tmem, exps, full, empty, b_ready, slots)
        else:
            self.epilogue(sm, tmem, x, xs, rows2, out, picks, exps, warp, lane,
                          tid - EPI * 32, rank, tile, part, b_ready, slots)  # fmt: skip
        if warp < EPI:
            cute.arch.cluster_wait()

    @cute.jit
    def produce1(self, sm, maps, w13_sf, w2_sf, expert, rank, tile, part, full, empty):
        KB, TPC, stages = self.KB, self.TPC, self.stages
        for n in cutlass.range(KB + NK2 * TPC, unroll=1):
            slot = n % stages
            if n >= stages:
                wait(empty + slot, ((n // stages) - 1) % 2, scope="cta")
            cute.arch.mbarrier_arrive_and_expect_tx(full + slot, STAGE + SF)
            dst = sm.iterator + self.off_w + slot * STAGE
            sfdst = sm.iterator + self.off_sfa + slot * SF
            if n < KB:
                kb = part * KB + n
                load_tma3(
                    dst,
                    maps.iterator,
                    full + slot,
                    Int32(expert * (2 * INTER) + tile * TILE),
                    Int32(kb),
                )
                src = (
                    w13_sf.iterator + ((Int64(expert) * TILES1 + tile) * NK1 + kb) * SF
                )
                copy_bulk(sfdst, src, full + slot, SF)
            else:
                m = n - KB
                t2 = rank * TPC + m // NK2
                kb2 = m % NK2
                load_tma3(
                    dst,
                    maps.iterator + 128,
                    full + slot,
                    Int32(expert * HIDDEN + t2 * TILE),
                    Int32(kb2),
                )
                src = w2_sf.iterator + ((Int64(expert) * TILES2 + t2) * NK2 + kb2) * SF
                copy_bulk(sfdst, src, full + slot, SF)

    @cute.jit
    def mma(self, sm, tmem, exps, full, empty, b_ready, slots):
        KB, TPC, stages, T, NE = self.KB, self.TPC, self.stages, self.T, self.NE
        lane = cute.arch.lane_idx()
        adesc = smem_desc(sm.iterator + self.off_w, True)
        b1desc = smem_desc(sm.iterator + self.off_b1, True)
        b2desc = smem_desc(sm.iterator + self.off_b2, True)
        sfa_desc = smem_desc(sm.iterator + self.off_sfa, False)
        sfb1_desc = smem_desc(sm.iterator + self.off_sfb1, False)
        sfb2_desc = smem_desc(sm.iterator + self.off_sfb2, False)
        wait_tmem(b_ready, 0, scope="cta")
        for b in cutlass.range_constexpr(KB):
            _copy_sf(tmem + self.col_sfb1 + 4 * b, sfb1_desc + ((b * 128) >> 4))
        for i in cutlass.range_constexpr(NE):
            if exps[i] >= 0:
                for n0 in cutlass.range(KB, unroll=1):
                    n = i * KB + n0
                    slot = n % stages
                    wait_tmem(full + slot, (n // stages) % 2, scope="cta")
                    _kblock_mma(
                        tmem + self.col_acc1 + COLS * i, adesc + ((slot * STAGE) >> 4),
                        b1desc + ((n0 * B_BYTES) >> 4), tmem + self.col_sfa + 4 * slot,
                        sfa_desc + ((slot * SF) >> 4), tmem + self.col_sfb1 + 4 * n0,
                        Uint32(n0 > 0),
                    )  # fmt: skip
                    _commit(empty + slot)
                    cute.arch.sync_warp()
                _commit(slots + i * (3 + TPC))
        na = self.active(exps)
        hsc = view(sm.iterator, self.off_hsc, Uint32, NE * TILES1 * COLS)
        sfb2 = view(sm.iterator, self.off_sfb2, Uint32, NE * NK2 * SF // 4)
        for i in cutlass.range_constexpr(NE):
            if exps[i] >= 0:
                sb = slots + i * (3 + TPC)
                # GEMM2's B scales: hsc[tile][token] holds the two UE8M0 bytes
                # of hidden 32-blocks 2 tile, 2 tile + 1.
                wait(sb + 2, 0)
                if lane < NK2 * T:
                    kb2 = lane // T
                    j = lane % T
                    h0 = i * TILES1 * COLS
                    word = (hsc[h0 + (2 * kb2) * COLS + j] & Uint32(0xFFFF)) | (
                        hsc[h0 + (2 * kb2 + 1) * COLS + j] << Uint32(16)
                    )
                    sfb2[(i * NK2 + kb2) * (SF // 4) + j * 4] = word
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                fence_tmem()
                for b in cutlass.range_constexpr(NK2):
                    _copy_sf(tmem + self.col_sfb2 + 4 * (i * NK2 + b),
                             sfb2_desc + (((i * NK2 + b) * SF) >> 4))  # fmt: skip
                for m in cutlass.range(NK2 * TPC, unroll=1):
                    n = na * KB + i * (NK2 * TPC) + m
                    slot = n % stages
                    kb2 = m % NK2
                    wait_tmem(full + slot, (n // stages) % 2, scope="cta")
                    _kblock_mma(
                        tmem + self.col_acc2 + COLS * (i * TPC + m // NK2),
                        adesc + ((slot * STAGE) >> 4),
                        b2desc + (((i * NK2 + kb2) * B_BYTES) >> 4),
                        tmem + self.col_sfa + 4 * slot, sfa_desc + ((slot * SF) >> 4),
                        tmem + self.col_sfb2 + 4 * (i * NK2 + kb2), Uint32(kb2 > 0),
                    )  # fmt: skip
                    _commit(empty + slot)
                    if kb2 == NK2 - 1:
                        _commit(sb + 3 + m // NK2)
                    cute.arch.sync_warp()

    @cute.jit
    def epilogue(self, sm, tmem, x, xs, rows2, out, picks, exps, warp, lane, e,
                 rank, tile, part, b_ready, slots):  # fmt: skip
        T, KS, KB, TPC, NE = self.T, self.KS, self.KB, self.TPC, self.NE
        quadrant = warp % 4
        row = quadrant * 32 + lane
        tl = tmem + (Uint32(quadrant * 32) << 16)

        # This CTA's K range of the tokens' MXFP8 codes (128B-swizzled B tiles)
        # and scales.
        items = KB * T * 8
        for i in cutlass.range_constexpr(-(-items // 128)):
            it = i * 128 + e
            if it < items:
                c = it % 8
                j = (it // 8) % T
                b = it // (8 * T)
                src = x.iterator + (j * HIDDEN + (part * KB + b) * TILE + c * 16)
                got = load_words(src, count=4, mutable=True)
                dst = sm.iterator + (self.off_b1 + b * B_BYTES + j * TILE
                                     + ((c ^ j) * 16))  # fmt: skip
                store_shared_words(dst, got)
        items = KB * T
        for i in cutlass.range_constexpr(-(-items // 128)):
            it = i * 128 + e
            if it < items:
                j = it % T
                b = it // T
                src = xs.iterator + (j * (HIDDEN // 32) + (part * KB + b) * 4)
                got = load_words(src, count=1, mutable=True)
                dst = sm.iterator + (self.off_sfb1 + b * 128 + j * 16)
                store_shared_words(dst, got)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(b_ready)

        # Route slot of each token for each slot's expert (-1: not routed here).
        kpos = cute.make_rmem_tensor(cute.make_layout((NE * 4,)), Int32)
        for i in cutlass.range_constexpr(NE):
            for j in cutlass.range_constexpr(T):
                kpos[i * 4 + j] = Int32(-1)
                for k in cutlass.range_constexpr(TOP_K):
                    if picks[j * TOP_K + k] == exps[i]:
                        kpos[i * 4 + j] = Int32(k)

        for i in cutlass.range_constexpr(NE):
            if exps[i] >= 0:
                sb = slots + i * (3 + TPC)
                wait_tmem(sb, 0, scope="cta")
                got = load_tmem(tl + self.col_acc1 + COLS * i, count=COLS)
                acc = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                for j in cutlass.range_constexpr(4):
                    acc[j] = got[j]
                if i == 0:
                    cute.arch.cluster_wait()
                pbase = self.off_part + i * self.part_bytes
                part_buf = view(sm.iterator, pbase, Float32, max(KS - 1, 1) * TILE * 4)
                if part != 0:
                    offset = pbase + ((part - 1) * TILE + row) * 16
                    dst = cute.recast_ptr(sm.iterator + cute.assume(offset, divby=16),
                                          dtype=Uint32)  # fmt: skip
                    store_async_dsmem(
                        dst,
                        tuple(Uint32(float_bits(acc[j])) for j in range(4)),
                        sb + 1,
                        rank - part,
                    )
                else:
                    if cutlass.const_expr(KS > 1):
                        wait(sb + 1, 0)
                        for p in cutlass.range_constexpr(1, KS):
                            for j in cutlass.range_constexpr(4):
                                acc[j] = (
                                    acc[j] + part_buf[((p - 1) * TILE + row) * 4 + j]
                                )
                    self.hidden(sm, acc, lane, quadrant, e, tile, sb + 2, i)

        for i in cutlass.range_constexpr(NE):
            expert = exps[i]
            if expert >= 0:
                sb = slots + i * (3 + TPC)
                for t in cutlass.range_constexpr(TPC):
                    t2 = rank * TPC + t
                    wait_tmem(sb + 3 + t, 0, scope="cta")
                    vals = load_tmem(
                        tl + self.col_acc2 + COLS * (i * TPC + t), count=COLS
                    )
                    logical = Int64(t2 * TILE) + Int64(rows2[row])
                    for j in cutlass.range_constexpr(T):
                        if kpos[i * 4 + j] >= 0:
                            _store_bf16(
                                out.iterator
                                + (
                                    Int64(j * TOP_K + kpos[i * 4 + j]) * HIDDEN
                                    + logical
                                ),
                                vals[j],
                            )

    @cute.jit
    def hidden(self, sm, acc, lane, quadrant, e, tile, hrecv, i):
        """SwiGLU of this row tile (lane l < 8 mod 16: up row of hidden value
        16 q + 2 (l % 8) + l // 16 % 2, lane l + 8 its gate row), MXFP8 per 32
        per token, sent with the scales to every CTA as slot i's hidden K block
        tile // 2, chunks 4 (tile % 2)..."""
        T, CL = self.T, self.CL
        amax_buf = view(sm.iterator, self.off_amax, Float32, 4 * COLS)
        expo = view(sm.iterator, self.off_expo, Int32, T * 2)
        up_lane = lane % 16 < 8
        act = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        for j in cutlass.range_constexpr(T):
            other = cute.arch.shuffle_sync_bfly(acc[j], offset=8)
            g = other
            u = acc[j]
            if not up_lane:
                g = acc[j]
                u = other
            a = g / (Float32(1.0) + cute.math.exp(-g)) * u
            act[j] = a
            magnitude = cute.arch.fmax(a, -a)
            if not up_lane:
                magnitude = Float32(0.0)
            bits = redux(float_bits(magnitude), "max")
            if lane == 0:
                amax_buf[quadrant * COLS + j] = bits_float(bits)
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        pair = quadrant // 2 * 2
        index = 16 * quadrant + 2 * (lane % 8) + lane // 16 % 2
        for j in cutlass.range_constexpr(T):
            amax = cute.arch.fmax(amax_buf[pair * COLS + j],
                                  amax_buf[(pair + 1) * COLS + j])  # fmt: skip
            exponent = mx_exponent(amax)
            if up_lane:
                byte = pack_fp8(
                    (act[j] * mx_rescale(exponent), Float32(0.0), Float32(0.0),
                     Float32(0.0))
                )  # fmt: skip
                sm[self.off_stage + j * 64 + index] = Uint8(byte & Uint32(0xFF))
            if lane == 0:  # noqa: SIM102
                if quadrant % 2 == 0:
                    expo[j * 2 + quadrant // 2] = exponent
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        # Item (peer, token, chunk q): 16 hidden bytes to K block tile // 2,
        # chunk 4 (tile % 2) + q of row `token` (128B swizzle).
        items = CL * T * 4
        for it0 in cutlass.range_constexpr(-(-items // 128)):
            it = it0 * 128 + e
            if it < items:
                q = it % 4
                j = (it // 4) % T
                peer = it // (4 * T)
                got = smem_words(sm.iterator + self.off_stage + j * 64 + q * 16)
                c = 4 * (tile % 2) + q
                offset = (self.off_b2 + (i * NK2 + tile // 2) * B_BYTES + j * TILE
                          + ((c ^ j) * 16))  # fmt: skip
                dst = cute.recast_ptr(sm.iterator + cute.assume(offset, divby=16),
                                      dtype=Uint32)  # fmt: skip
                store_async_dsmem(dst, got, hrecv, peer)
        items = CL * T
        for it0 in cutlass.range_constexpr(-(-items // 128)):
            it = it0 * 128 + e
            if it < items:
                j = it % T
                peer = it // T
                word = Uint32(expo[j * 2]) | (Uint32(expo[j * 2 + 1]) << Uint32(8))
                offset = self.off_hsc + ((i * TILES1 + tile) * COLS + j) * 4
                dst = cute.recast_ptr(sm.iterator + cute.assume(offset, divby=4),
                                      dtype=Uint32)  # fmt: skip
                store_async_dsmem(dst, word, hrecv, peer)


def _cols(tokens: int) -> int:
    return 8 if tokens <= 8 else 16 if tokens <= 16 else 32


class _MegaMxManyKernel:
    CL, KS = 8, 2
    KB = NK1 // KS  # 24 GEMM1 K blocks per CTA
    TPC = TILES2 // CL  # 6 GEMM2 tiles per CTA
    G2N = NK2 * TPC  # 12 GEMM2 ring stages per slot
    SMEM_LIMIT = 232448 - 1024

    def __init__(self, tokens: int, scale: float, clusters: int):
        assert 5 <= tokens <= 32
        self.T, self.scale, self.P = tokens, scale, clusters
        self.COLS = COLS = _cols(tokens)
        self.TPR = -(-tokens // self.CL)  # tokens routed per CTA
        self.BB = COLS * TILE  # one K128 block of the tokens
        self.CH = -(-tokens // 4)  # 16-byte partial chunks per row
        # TMEM: acc1 x2, acc2 (TPC tiles), B scales of GEMM1, of GEMM2 x2, A scales.
        self.col_acc1 = 0
        self.col_acc2 = 2 * COLS
        self.col_sfb1 = -(-(2 + self.TPC) * COLS // 32) * 32
        self.col_sfb2 = self.col_sfb1 + 4 * self.KB
        self.col_sfa = self.col_sfb2 + 4 * NK2 * 2
        stages = 10
        while (
            self._layout(stages)[0] > self.SMEM_LIMIT or self.col_sfa + 4 * stages > 512
        ):
            stages -= 1
        self.stages = stages
        self.smem, self.off = self._layout(stages)
        # The routed tokens' logits land in the (not yet used) weight ring.
        assert stages * STAGE >= self.TPR * EXPERTS * 4
        self.tmem_cols = 256 if self.col_sfa + 4 * stages <= 256 else 512

    def _layout(self, stages):
        off = 0
        offs = {}

        def take(name, size, align=16):
            nonlocal off
            off = (off + align - 1) // align * align
            offs[name] = off
            off += size

        take("w", stages * STAGE, 1024)
        take("b1", stages * self.BB, 1024)
        take("sfa", stages * SF, 128)
        take("b2", 2 * NK2 * self.BB, 1024)
        take("sfb1", self.KB * SF, 128)
        take("sfb2", 2 * NK2 * SF, 128)
        take("stage", 68 * self.COLS, 128)  # owner: hidden chunks [q][token], scales
        offs["zero_end"] = off
        # Partial [chunk][row] x 16 B; the owner reuses it as the SwiGLU
        # scratch [token][row + row // 32] (stride 132 words).
        take("part", max(TILE * self.CH * 16, self.COLS * 132 * 4), 128)
        take("hsc", 2 * TILES1 * self.COLS * 4)
        take("picks", self.T * TOP_K * 4)
        take("rscr", self.TPR * 2 * TOP_K * 4)
        take("mask", 8 * 4)
        take("list", EXPERTS * 4 + 16)
        take("kpos", 2 * 32 * 4)
        take("bar", self.nbars(stages) * 8, 8)
        take("tmem", 16)
        return off, offs

    def nbars(self, stages):
        # full, empty, acc1 full/empty x2, prt, hrecv x2, b2free x2, acc2 full
        # x TPC, acc2 empty, picks, logits.
        return 2 * stages + 4 + 1 + 2 + 2 + self.TPC + 1 + 2

    def hbytes(self):
        """Hidden bytes each CTA receives per slot: 4 owners x (chunks + scales)."""
        return TILES1 * 68 * self.COLS

    @cute.jit
    def __call__(
        self, maps: cute.Tensor, slots: cute.Tensor, template: cute.Tensor,
        w13_sf: cute.Tensor, w2_sf: cute.Tensor, x: cute.Tensor, xs: cute.Tensor,
        logits: cute.Tensor, bias: cute.Tensor, rows2: cute.Tensor, out: cute.Tensor,
        ids: cute.Tensor, weights: cute.Tensor, st: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(
            maps,
            slots,
            template,
            w13_sf,
            w2_sf,
            x,
            xs,
            logits,
            bias,
            rows2,
            out,
            ids,
            weights,
        ).launch(  # fmt: skip
            grid=(self.P * self.CL, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(self.CL, 1, 1),
            smem=self.smem + 1024,
            stream=st,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self, maps: cute.Tensor, slots: cute.Tensor, template: cute.Tensor,
        w13_sf: cute.Tensor, w2_sf: cute.Tensor, x: cute.Tensor, xs: cute.Tensor,
        logits: cute.Tensor, bias: cute.Tensor, rows2: cute.Tensor, out: cute.Tensor,
        ids: cute.Tensor, weights: cute.Tensor,
    ):  # fmt: skip
        T, TPR, CL, KS, stages, o = (
            self.T,
            self.TPR,
            self.CL,
            self.KS,
            self.stages,
            self.off,
        )
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster = cta // CL
        tile = rank // KS
        part = rank % KS
        xmap = slots.iterator + cta * 128

        sm = alloc(cutlass.utils.SmemAllocator(), Uint8, self.smem, 1024)
        bars = view(sm.iterator, o["bar"], Uint64, self.nbars(stages))
        full = bars.iterator
        empty = full + stages
        acc1_full = empty + stages
        acc1_empty = acc1_full + 2
        prt = acc1_empty + 2
        hrecv = prt + 1
        b2free = hrecv + 2
        acc2_full = b2free + 2
        acc2_empty = acc2_full + self.TPC
        rbar = acc2_empty + 1
        lbar = rbar + 1
        tmem_base = view(sm.iterator, o["tmem"], Uint32, 1)
        mask = view(sm.iterator, o["mask"], Uint32, 8)
        picks = view(sm.iterator, o["picks"], Int32, T * TOP_K)
        dlist = view(sm.iterator, o["list"], Int32, EXPERTS + 4)

        first = rank * TPR
        mine = T - first
        if mine > TPR:
            mine = Int32(TPR)
        if mine < 0:
            mine = Int32(0)

        offsets = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        for j in cutlass.range_constexpr(8):
            # Issued here, not sunk to its use after the logits wait.
            offsets[j] = load_words(
                bias.iterator + j * 32 + lane, count=1, mutable=True,
                result_type=Float32, word_type="f32",
            )[0]  # fmt: skip
        if tid == 0:
            for s in cutlass.range_constexpr(stages):
                cute.arch.mbarrier_init(full + s, 1)
                cute.arch.mbarrier_init(empty + s, 1)
            for b in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(acc1_full + b, 1)
                cute.arch.mbarrier_init(acc1_empty + b, 4)
                cute.arch.mbarrier_init(hrecv + b, 1)
                cute.arch.mbarrier_init(b2free + b, CL)
                cute.arch.mbarrier_arrive_and_expect_tx(hrecv + b, self.hbytes())
            cute.arch.mbarrier_init(prt, 1)
            if part == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(prt, TILE * self.CH * 16)
            for t in cutlass.range_constexpr(self.TPC):
                cute.arch.mbarrier_init(acc2_full + t, 1)
            cute.arch.mbarrier_init(acc2_empty, 4)
            cute.arch.mbarrier_init(rbar, 1)
            cute.arch.mbarrier_arrive_and_expect_tx(rbar, T * TOP_K * 4)
            cute.arch.mbarrier_init(lbar, 1)
            cute.arch.mbarrier_init_fence()
            acquire_tensormap_asm(maps.iterator)
            acquire_tensormap_asm(maps.iterator + 128)
        if warp == 1:
            cute.arch.alloc_tmem(self.tmem_cols, tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
        words = cute.recast_ptr(sm.iterator + o["b2"], dtype=Uint32)
        chunks = (o["zero_end"] - o["b2"]) // 16
        for i in cutlass.range_constexpr(-(-chunks // THREADS)):
            if i * THREADS + tid < chunks:
                store_shared_words(words + (i * THREADS + tid) * 4, (Uint32(0),) * 4)
        if tid < 8:
            mask[tid] = Uint32(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.cluster_arrive()
        fence_tmem(before=True)
        cute.arch.sync_threads()
        fence_tmem()
        tmem = tmem_base[0]

        cute.arch.griddepcontrol_wait()
        if tid == 0:  # noqa: SIM102
            if mine > 0:
                cute.arch.mbarrier_arrive_and_expect_tx(lbar, mine * EXPERTS * 4)
                copy_g2s(sm.iterator + o["w"], logits.iterator + first * EXPERTS,
                         mine * EXPERTS * 4, lbar)  # fmt: skip
        if warp < mine:
            self.route(sm, lbar, offsets, warp, first + warp, lane, cta, ids, weights)
        if tid == THREADS - 32:  # a warp that never routes (TPR <= 4)
            _point_token_map(xmap, template.iterator, x.iterator)
        cute.arch.cluster_wait()
        if warp < mine:
            self.send_picks(sm, warp, first + warp, lane, rbar)
        self.stage_sfb1(sm, xs, tid, part)
        wait(rbar, 0)
        for i in cutlass.range_constexpr(-(-T * TOP_K // THREADS)):
            k = i * THREADS + tid
            if k < T * TOP_K:
                e = picks[k]
                _smem_or(mask.iterator + e // 32, Uint32(1) << Uint32(e % 32))
        cute.arch.sync_threads()
        if warp == 0:
            count = Int32(0)
            below = (Uint32(1) << Uint32(lane)) - Uint32(1)
            for w in cutlass.range_constexpr(8):
                m = Uint32(mask[w])
                if (m >> Uint32(lane)) & Uint32(1) != 0:
                    dlist[count + Int32(_popc(m & below))] = Int32(w * 32) + lane
                count = count + Int32(_popc(m))
            if lane == 0:
                dlist[EXPERTS] = count
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()
        distinct = dlist[EXPERTS]
        n = Int32(0)
        if distinct > cluster:
            n = (distinct - cluster + self.P - 1) // self.P
        if n > 0:
            if warp == 0:
                if lane == 0:
                    acquire_tensormap_asm(xmap)
                    self.produce(sm, maps, xmap, w13_sf, w2_sf, dlist, n, cluster, rank,
                                 tile, part, full, empty)  # fmt: skip
            elif warp == 1:
                self.mma(sm, tmem, n, full, empty, acc1_full, acc1_empty, hrecv,
                         acc2_full, acc2_empty)  # fmt: skip
            else:
                self.epilogue(sm, tmem, rows2, out, picks, dlist, n, cluster, warp,
                              lane, tid - EPI * 32, rank, tile, part, acc1_full,
                              acc1_empty, prt, hrecv, b2free, acc2_full,
                              acc2_empty)  # fmt: skip
        release_tmem(tmem, self.tmem_cols, warp, 1)

    @cute.jit
    def route(self, sm, lbar, offsets, w, token, lane, cta, ids, weights):
        """`_MegaMxKernel.route` of one token; the picks and scores land in
        warp `w`'s scratch."""
        scores = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        keys = cute.make_rmem_tensor(cute.make_layout((8,)), Uint64)
        wait(lbar, 0, scope="cta")
        lg = view(
            sm.iterator, self.off["w"], Float32, (self.TPR, EXPERTS), (EXPERTS, 1)
        )
        for j in cutlass.range_constexpr(8):
            scores[j] = lg[w, j * 32 + lane]
        for j in cutlass.range_constexpr(8):
            scores[j] = routing_sigmoid(scores[j])
            key = _ordered(routing_add(scores[j], offsets[j]))
            keys[j] = (Uint64(key) << Uint64(32)) | Uint64(~Uint32(j * 32 + lane))
        for a, b in _SORT8:
            ka, kb = keys[a], keys[b]
            sa, sb = scores[a], scores[b]
            swap = kb > ka
            keys[a] = kb if swap else ka
            keys[b] = ka if swap else kb
            scores[a] = sb if swap else sa
            scores[b] = sa if swap else sb
        scr = view(sm.iterator, self.off["rscr"] + w * 2 * TOP_K * 4, Int32, TOP_K)
        chosen = view(sm.iterator, self.off["rscr"] + w * 2 * TOP_K * 4 + TOP_K * 4,
                      Float32, TOP_K)  # fmt: skip
        for r in cutlass.range_constexpr(TOP_K):
            head_hi = Uint32(keys[0] >> Uint64(32))
            head_e = ~Uint32(keys[0] & Uint64(0xFFFFFFFF))
            top = redux(head_hi, "max")
            winner = redux(head_e if head_hi == top else Uint32(0xFFFFFFFF), "min")
            if head_e == winner:
                scr[r] = Int32(winner)
                chosen[r] = scores[0]
                for i in cutlass.range_constexpr(7):
                    keys[i] = keys[i + 1]
                    scores[i] = scores[i + 1]
                keys[7] = Uint64(0)
        cute.arch.sync_warp()
        my_score = Float32(0.0)
        if lane < TOP_K:
            my_score = chosen[lane]
        total = my_score
        for shift in cutlass.range_constexpr(3):
            total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << shift)
        if lane < TOP_K:  # noqa: SIM102
            if cta < self.CL:
                wt = routing_weight(my_score, total, Float32(self.scale))
                weights[token * TOP_K + lane] = BFloat16(wt)
                ids[token * TOP_K + lane] = scr[lane]

    @cute.jit
    def stage_sfb1(self, sm, xs, tid, part):
        """GEMM1 B scales of this CTA's K range (token j of K block b at
        b * 512 + 16 j), all loads in flight at once."""
        T, KB = self.T, self.KB
        items = KB * T
        n = -(-items // THREADS)
        got = cute.make_rmem_tensor(cute.make_layout((n,)), Uint32)
        for i in cutlass.range_constexpr(n):
            it = i * THREADS + tid
            if it < items:
                j = it % T
                b = it // T
                src = xs.iterator + (j * (HIDDEN // 32) + (part * KB + b) * 4)
                got[i] = load_words(src, count=1, mutable=True)[0]
        for i in cutlass.range_constexpr(n):
            it = i * THREADS + tid
            if it < items:
                j = it % T
                b = it // T
                dst = sm.iterator + (self.off["sfb1"] + b * SF + j * 16)
                store_shared_words(dst, (got[i],))
        cute.arch.fence_proxy("async.shared", space="cta")

    @cute.jit
    def send_picks(self, sm, w, token, lane, rbar):
        scr = view(sm.iterator, self.off["rscr"] + w * 2 * TOP_K * 4, Int32, TOP_K)
        if lane < TOP_K:
            pick = scr[lane]
            offset = self.off["picks"] + (token * TOP_K + lane) * 4
            dst = cute.recast_ptr(sm.iterator + cute.assume(offset, divby=4),
                                  dtype=Uint32)  # fmt: skip
            for peer in cutlass.range_constexpr(self.CL):
                store_async_dsmem(dst, Uint32(pick), rbar, peer)

    @cute.jit
    def produce(self, sm, maps, xmap, w13_sf, w2_sf, dlist, n, cluster, rank, tile,
                part, full, empty):  # fmt: skip
        """Ring order G1(0), G1(1), G2(0), G1(2), G2(1), ..., G2(n - 1)."""
        stages, o, BB, KB, G2N = self.stages, self.off, self.BB, self.KB, self.G2N
        for p in cutlass.range(n + 1, unroll=1):
            if p < n:
                expert = dlist[cluster + p * self.P]
                base = p * KB + (p - 1 if p > 0 else 0) * G2N
                for k in cutlass.range(KB, unroll=1):
                    r = base + k
                    slot = r % stages
                    if r >= stages:
                        wait(empty + slot, ((r // stages) - 1) % 2, scope="cta")
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        full + slot, STAGE + SF + BB
                    )
                    kb = part * KB + k
                    load_tma3(
                        sm.iterator + o["w"] + slot * STAGE, maps.iterator, full + slot,
                        Int32(expert * (2 * INTER) + tile * TILE), Int32(kb),
                    )  # fmt: skip
                    src = (
                        w13_sf.iterator
                        + ((Int64(expert) * TILES1 + tile) * NK1 + kb) * SF
                    )
                    copy_bulk(sm.iterator + o["sfa"] + slot * SF, src, full + slot, SF)
                    _load_tokens(
                        sm.iterator + o["b1"] + slot * BB, xmap, full + slot, kb
                    )
            if p >= 1:
                expert = dlist[cluster + (p - 1) * self.P]
                base = (p + 1 if p < n else n) * KB + (p - 1) * G2N
                for m in cutlass.range(G2N, unroll=1):
                    r = base + m
                    slot = r % stages
                    if r >= stages:
                        wait(empty + slot, ((r // stages) - 1) % 2, scope="cta")
                    cute.arch.mbarrier_arrive_and_expect_tx(full + slot, STAGE + SF)
                    t2 = rank * self.TPC + m // NK2
                    kb2 = m % NK2
                    load_tma3(
                        sm.iterator + o["w"] + slot * STAGE, maps.iterator + 128,
                        full + slot, Int32(expert * HIDDEN + t2 * TILE), Int32(kb2),
                    )  # fmt: skip
                    src = (
                        w2_sf.iterator
                        + ((Int64(expert) * TILES2 + t2) * NK2 + kb2) * SF
                    )
                    copy_bulk(sm.iterator + o["sfa"] + slot * SF, src, full + slot, SF)

    @cute.jit
    def mma(self, sm, tmem, n, full, empty, acc1_full, acc1_empty, hrecv, acc2_full,
            acc2_empty):  # fmt: skip
        stages, o, BB, COLS, T = self.stages, self.off, self.BB, self.COLS, self.T
        KB, G2N = self.KB, self.G2N
        lane = cute.arch.lane_idx()
        adesc = smem_desc(sm.iterator + o["w"], True)
        b1desc = smem_desc(sm.iterator + o["b1"], True)
        b2desc = _interleaved_desc(sm.iterator + o["b2"], COLS * 16)
        sfa_desc = smem_desc(sm.iterator + o["sfa"], False)
        sfb1_desc = smem_desc(sm.iterator + o["sfb1"], False)
        sfb2_desc = smem_desc(sm.iterator + o["sfb2"], False)
        hsc = view(sm.iterator, o["hsc"], Uint32, 2 * TILES1 * COLS)
        sfb2 = view(sm.iterator, o["sfb2"], Uint32, 2 * NK2 * SF // 4)
        for b in cutlass.range_constexpr(KB):
            _copy_sf(tmem + self.col_sfb1 + 4 * b, sfb1_desc + ((b * SF) >> 4))
        for p in cutlass.range(n + 1, unroll=1):
            if p < n:
                b = p % 2
                if p >= 2:
                    wait_tmem(acc1_empty + b, ((p // 2) - 1) % 2, scope="cta")
                base = p * KB + (p - 1 if p > 0 else 0) * G2N
                for k in cutlass.range(KB, unroll=1):
                    r = base + k
                    slot = r % stages
                    wait_tmem(full + slot, (r // stages) % 2, scope="cta")
                    _kblock_mma(
                        tmem + self.col_acc1 + COLS * b, adesc + ((slot * STAGE) >> 4),
                        b1desc + ((slot * BB) >> 4), tmem + self.col_sfa + 4 * slot,
                        sfa_desc + ((slot * SF) >> 4), tmem + self.col_sfb1 + 4 * k,
                        Uint32(k > 0), cols=COLS,
                    )  # fmt: skip
                    _commit(empty + slot)
                    cute.arch.sync_warp()
                _commit(acc1_full + b)
            if p >= 1:
                s = p - 1
                b = s % 2
                # GEMM2's B scales: hsc[tile][token] holds the two UE8M0 bytes
                # of hidden 32-blocks 2 tile, 2 tile + 1.
                wait(hrecv + b, (s // 2) % 2)
                for i in cutlass.range_constexpr(-(-NK2 * T // 32)):
                    it = i * 32 + lane
                    if it < NK2 * T:
                        kb2 = it // T
                        j = it % T
                        h0 = b * TILES1 * COLS
                        word = (hsc[h0 + (2 * kb2) * COLS + j] & Uint32(0xFFFF)) | (
                            hsc[h0 + (2 * kb2 + 1) * COLS + j] << Uint32(16)
                        )
                        sfb2[(b * NK2 + kb2) * (SF // 4) + j * 4] = word
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                if lane == 0:  # noqa: SIM102
                    if s + 2 < n:
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            hrecv + b, self.hbytes()
                        )
                fence_tmem()
                for kb in cutlass.range_constexpr(NK2):
                    _copy_sf(tmem + self.col_sfb2 + 4 * (b * NK2 + kb),
                             sfb2_desc + (((b * NK2 + kb) * SF) >> 4))  # fmt: skip
                if s >= 1:
                    wait_tmem(acc2_empty, (s - 1) % 2, scope="cta")
                base = (p + 1 if p < n else n) * KB + s * G2N
                for m in cutlass.range(G2N, unroll=1):
                    r = base + m
                    slot = r % stages
                    kb2 = m % NK2
                    wait_tmem(full + slot, (r // stages) % 2, scope="cta")
                    _kblock_mma(
                        tmem + self.col_acc2 + COLS * (m // NK2),
                        adesc + ((slot * STAGE) >> 4),
                        b2desc + (((b * NK2 + kb2) * BB) >> 4),
                        tmem + self.col_sfa + 4 * slot, sfa_desc + ((slot * SF) >> 4),
                        tmem + self.col_sfb2 + 4 * (b * NK2 + kb2), Uint32(kb2 > 0),
                        cols=COLS, bstep=2 * COLS,
                    )  # fmt: skip
                    _commit(empty + slot)
                    if kb2 == NK2 - 1:
                        _commit(acc2_full + m // NK2)
                    cute.arch.sync_warp()

    @cute.jit
    def epilogue(self, sm, tmem, rows2, out, picks, dlist, n, cluster, warp, lane, e,
                 rank, tile, part, acc1_full, acc1_empty, prt, hrecv, b2free,
                 acc2_full, acc2_empty):  # fmt: skip
        T, COLS, o, CH, KS = self.T, self.COLS, self.off, self.CH, self.KS
        quadrant = warp % 4
        row = quadrant * 32 + lane
        tl = tmem + (Uint32(quadrant * 32) << 16)

        part_buf = view(sm.iterator, o["part"], Float32, TILE * CH * 4)
        kpos = view(sm.iterator, o["kpos"], Int32, 64)
        for p in cutlass.range(n + 1, unroll=1):
            if p < n:
                b = p % 2
                wait_tmem(acc1_full + b, (p // 2) % 2, scope="cta")
                got = load_tmem(tl + self.col_acc1 + COLS * b, count=COLS)
                fence_tmem(before=True)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(acc1_empty + b)
                acc = cute.make_rmem_tensor(cute.make_layout((CH * 4,)), Float32)
                for j in cutlass.range_constexpr(CH * 4):
                    acc[j] = got[j]
                if part != 0:
                    # The owner consumed partial p - 1 once its hidden p - 1 arrived.
                    if p >= 1:
                        wait(hrecv + (p - 1) % 2, ((p - 1) // 2) % 2)
                    if e == 0:
                        _bulk_wait_read()
                    cute.arch.barrier(barrier_id=3, number_of_threads=128)
                    for c in cutlass.range_constexpr(CH):
                        store_shared_words(
                            sm.iterator + o["part"] + (c * TILE + row) * 16,
                            tuple(Uint32(float_bits(acc[4 * c + j])) for j in range(4)),
                        )  # fmt: skip
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.barrier(barrier_id=3, number_of_threads=128)
                    if e == 0:
                        copy_s2cluster(
                            sm.iterator + o["part"], sm.iterator + o["part"], prt,
                            rank - part, size=TILE * CH * 16,
                        )  # fmt: skip
                        _bulk_commit()
                else:
                    wait(prt, p % 2)
                    if e == 0:  # noqa: SIM102
                        if p + 1 < n:
                            cute.arch.mbarrier_arrive_and_expect_tx(prt, TILE * CH * 16)
                    for j in cutlass.range_constexpr(T):
                        acc[j] = acc[j] + part_buf[((j // 4) * TILE + row) * 4 + j % 4]
                    if p >= 2:
                        wait(b2free + b, ((p - 2) // 2) % 2)
                    self.hidden(sm, acc, quadrant, e, tile, hrecv + b, b, row)
            if p >= 1:
                s = p - 1
                b = s % 2
                expert = dlist[cluster + s * self.P]
                if e < T:
                    kp = Int32(-1)
                    for k in cutlass.range_constexpr(TOP_K):
                        if picks[e * TOP_K + k] == expert:
                            kp = Int32(k)
                    kpos[b * 32 + e] = kp
                cute.arch.barrier(barrier_id=2, number_of_threads=128)
                kr = cute.make_rmem_tensor(cute.make_layout((T,)), Int32)
                for j in cutlass.range_constexpr(T):
                    kr[j] = kpos[b * 32 + j]
                for t in cutlass.range_constexpr(self.TPC):
                    wait_tmem(acc2_full + t, s % 2, scope="cta")
                    if cutlass.const_expr(t == self.TPC - 1):  # noqa: SIM102
                        # Hidden buffer b is free at the 4 owners once all 8
                        # CTAs' GEMM2 of slot s is done.
                        if e == 0:  # noqa: SIM102
                            if s + 2 < n:
                                for q in cutlass.range_constexpr(TILES1):
                                    cute.arch.mbarrier_arrive(
                                        b2free + b, q * KS, relaxed=True,
                                        scope=nvvm.MemScopeKind.CLUSTER,
                                    )  # fmt: skip
                    vals = load_tmem(tl + self.col_acc2 + COLS * t, count=COLS)
                    logical = Int64((rank * self.TPC + t) * TILE) + Int64(rows2[row])
                    for j in cutlass.range_constexpr(T):
                        if kr[j] >= 0:
                            _store_bf16(
                                out.iterator
                                + (Int64(j * TOP_K + kr[j]) * HIDDEN + logical),
                                vals[j],
                            )
                fence_tmem(before=True)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(acc2_empty)

    @cute.jit
    def hidden(self, sm, acc, quadrant, e, tile, hrecv, b, row):
        """SwiGLU + MXFP8 hidden of this row tile (`_MegaMxKernel.hidden`'s
        math), one (token j, 16-value quadrant q) task per thread: the summed
        accumulators go to a token-major scratch, task (j, q) reads its 16
        up/gate pairs (up row of hidden 16 q + r: 32 q + 16 (r % 2) + r // 2,
        gate row + 8), forms one 16-byte FP8 chunk and the 32-block exponent
        (pair q ^ 1), then 8 bulk copies send chunks + scales to every CTA's
        hidden buffer b."""
        T, COLS, o, CL = self.T, self.COLS, self.off, self.CL
        scratch = view(sm.iterator, o["part"], Float32, COLS * 132)
        if e < CL:
            _bulk_wait_read()  # the previous slot's copies have read the stage
        cute.arch.barrier(barrier_id=1, number_of_threads=128)  # partials read
        for j in cutlass.range_constexpr(T):
            scratch[j * 132 + row + quadrant] = acc[j]
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        if e < 4 * COLS:
            j = e // 4
            q = e % 4
            base = j * 132 + 33 * q
            mag = Uint32(0)
            act = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
            for r in cutlass.range_constexpr(16):
                up = base + 16 * (r % 2) + r // 2
                u = scratch[up]
                g = scratch[up + 8]
                if j >= T:  # stale scratch: keep it off the SFU / divide slow paths
                    u = Float32(0.0)
                    g = Float32(0.0)
                act[r] = g / (Float32(1.0) + cute.math.exp(-g)) * u
                bits = Uint32(float_bits(cute.arch.fmax(act[r], -act[r])))
                mag = bits if bits > mag else mag
            other = Uint32(cute.arch.shuffle_sync_bfly(mag, offset=1))
            mag = other if other > mag else mag
            exponent = mx_exponent(bits_float(mag))
            rescale = mx_rescale(exponent)
            packed = tuple(
                pack_fp8(tuple(act[4 * w + i] * rescale for i in range(4)))
                for w in range(4)
            )
            partner = Int32(cute.arch.shuffle_sync_bfly(exponent, offset=2))
            if j < T:
                store_shared_words(
                    sm.iterator + o["stage"] + (q * COLS + j) * 16, packed
                )
                if q == 0:
                    stage_hsc = view(sm.iterator, o["stage"] + 64 * COLS, Uint32, COLS)
                    stage_hsc[j] = Uint32(exponent) | (Uint32(partner) << Uint32(8))
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        if e < CL:
            dst = o["b2"] + (b * NK2 + tile // 2) * self.BB + 4 * (tile % 2) * COLS * 16
            copy_s2cluster(sm.iterator + dst, sm.iterator + o["stage"], hrecv, e,
                           size=64 * COLS)  # fmt: skip
            dst = o["hsc"] + (b * TILES1 + tile) * COLS * 4
            copy_s2cluster(sm.iterator + dst, sm.iterator + o["stage"] + 64 * COLS,
                           hrecv, e, size=4 * COLS)  # fmt: skip
            _bulk_commit()


def _weight_map(weight: torch.Tensor) -> torch.Tensor:
    """Row-major [E, N, K] FP8 as (128 K bytes, E * N rows, K / 128 blocks)."""
    experts, n, k = weight.shape
    spec = (
        weight.data_ptr(),
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
        (TILE, experts * n, k // TILE),
        (k, TILE),
        (TILE, TILE, 1),
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
    )
    return tensor_maps([spec], weight.device)


def _token_maps(base: torch.Tensor, counts) -> torch.Tensor:
    """Per token count T: [T, H] row-major FP8 as (128 K bytes, T rows, H / 128
    blocks) in boxes of `_cols(T)` rows (rows past T zero-filled). The global
    address (`base`) is a placeholder each launch replaces."""
    specs = [
        (
            base.data_ptr(),
            cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
            (TILE, t, HIDDEN // TILE),
            (HIDDEN, TILE),
            (TILE, _cols(t), 1),
            cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
            cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        )
        for t in counts
    ]
    return tensor_maps(specs, base.device)


def _shuffled_rows(n: int) -> torch.Tensor:
    from flashinfer.utils import get_shuffle_matrix_a_row_indices

    return get_shuffle_matrix_a_row_indices(torch.empty(n, 4, dtype=torch.uint8), TILE)


def _layout_matches() -> bool:
    """Whether the served weights' row orders are the ones the kernel assumes:
    W13 after TRTLLM-Gen's gated interleave and 128-row shuffle (row r of
    tile t: linear row 64 t + i(r) for r % 16 < 8, else that gate row), and W2
    rows shuffled identically within every 128-row tile."""
    from flashinfer.fused_moe.core import (
        get_reorder_rows_for_gated_act_gemm_row_indices,
    )

    gated = get_reorder_rows_for_gated_act_gemm_row_indices(
        torch.empty(2 * INTER, 4, dtype=torch.uint8)
    )
    rows = gated[_shuffled_rows(2 * INTER)].view(-1, TILE)
    p = torch.arange(TILE)
    index = 16 * (p // 32) + 2 * (p % 8) + p // 16 % 2
    up = p % 16 < 8
    for t in range(rows.shape[0]):
        if not torch.equal(rows[t, up], 64 * t + index[up]):
            return False
        if not torch.equal(rows[t, ~up], INTER + 64 * t + index[~up]):
            return False
    rows2 = _shuffled_rows(HIDDEN).view(-1, TILE)
    offsets = torch.arange(0, HIDDEN, TILE)
    return torch.equal(rows2 - offsets[:, None], rows2[:1].expand_as(rows2))


def supported(
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    top_k: int,
) -> bool:
    """Whether `MegaMx` handles these served MXFP8 experts: GLM-5.4's TP8
    shapes (all 256 experts on the rank), top-8, on an SM100-family GPU."""
    return (
        w13.is_cuda
        and torch.cuda.get_device_capability(w13.device)[0] == 10
        and w13.dtype == w2.dtype == torch.float8_e4m3fn
        and tuple(w13.shape) == (EXPERTS, 2 * INTER, HIDDEN)
        and tuple(w2.shape) == (EXPERTS, HIDDEN, INTER)
        and w13.is_contiguous()
        and w2.is_contiguous()
        and w13_sf.element_size() == w2_sf.element_size() == 1
        and w13_sf.numel() == w13.numel() // 32
        and w2_sf.numel() == w2.numel() // 32
        and w13_sf.is_contiguous()
        and w2_sf.is_contiguous()
        and top_k == TOP_K
    )


_compiled: dict = {}


class MegaMx:
    """Routed experts (routing + GEMM1 + SwiGLU + MXFP8 hidden + GEMM2) of 1-32
    tokens in one launch, on the served TRTLLM-Gen MXFP8 weights in place.

    Args:
        w13: FP8 [E, 2I, H] as `_shuffle_mxfp8_moe_weights` leaves it.
        w13_sf: its UE8M0 scales (block-scale interleaved).
        w2: FP8 [E, H, I], likewise.
        w2_sf: its UE8M0 scales.
        bias: the routing correction bias [E].
        scale: the routed scaling factor.

    Raises:
        ValueError: the experts are not ones `supported` accepts.

    """

    CLUSTER = 8
    STAGES = 10
    # 8-CTA clusters co-resident at one CTA per SM (GPC-bound on 152 SMs).
    MAX_CLUSTERS = 15
    # `_MegaMxKernel` up to here (faster at 1-4 tokens), `_MegaMxManyKernel` above.
    SMALL_TOKENS = 4
    MAX_TOKENS = 32

    def __init__(
        self,
        w13: torch.Tensor,
        w13_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        bias: torch.Tensor,
        *,
        scale: float,
    ):
        if not supported(w13, w13_sf, w2, w2_sf, TOP_K) or bias.numel() != EXPERTS:
            raise ValueError(
                "MegaMx takes TRTLLM-Gen MXFP8 experts of shape "
                f"[{EXPERTS}, {2 * INTER}, {HIDDEN}] / [{EXPERTS}, {HIDDEN}, {INTER}] "
                f"on SM100, got {tuple(w13.shape)} / {tuple(w2.shape)} "
                f"({w13.dtype}) on {w13.device}"
            )
        if not _layout_matches():
            raise ValueError("TRTLLM-Gen's MXFP8 weight row order changed")
        device = w13.device
        rows = _shuffled_rows(HIDDEN).view(-1, TILE)
        self.rows2 = rows[0].to(device=device, dtype=torch.int32)
        # The tensor maps point into the weights: keep them alive.
        self.w13, self.w2 = w13, w2
        self.w13_sf = w13_sf.view(torch.uint8).reshape(-1)
        self.w2_sf = w2_sf.view(torch.uint8).reshape(-1)
        self.bias = bias.float().contiguous()
        # Sources of the tensors above, rederived after a weight update.
        self.sources = (w13_sf, w2_sf, bias)
        self.addresses = (w13.data_ptr(), w2.data_ptr())
        self.maps = torch.cat([_weight_map(w13), _weight_map(w2)])
        self.scale = float(scale)
        self.identity = torch.arange(
            self.MAX_TOKENS * TOP_K, dtype=torch.int32, device=device
        ).view(self.MAX_TOKENS, TOP_K)
        # Token tensor map templates per token count (base address replaced
        # per launch) and one live map per CTA of the 5-32 token kernel.
        small = self.SMALL_TOKENS
        self.token_maps = _token_maps(w13, range(small + 1, self.MAX_TOKENS + 1))
        self.token_maps = self.token_maps.view(-1, 128)
        self.map_slots = torch.zeros(
            self.MAX_CLUSTERS * self.CLUSTER * 128, dtype=torch.uint8, device=device
        )

    def process_weights_after_loading(self) -> None:
        """After a weight update: refill the scale and bias copies in place.
        The weights must not have moved: the tensor maps address them."""
        if (self.w13.data_ptr(), self.w2.data_ptr()) != self.addresses:
            raise RuntimeError(
                "GLM Loop MegaMx: the routed expert weights moved; the tensor "
                "maps would read the old storage"
            )
        w13_sf, w2_sf, bias = self.sources
        for name, value in (
            ("w13_sf", w13_sf.view(torch.uint8).reshape(-1)),
            ("w2_sf", w2_sf.view(torch.uint8).reshape(-1)),
            ("bias", bias.float().contiguous()),
        ):
            if getattr(self, name).data_ptr() != value.data_ptr():  # else a view
                refill_derived(self, name, value)

    def _key(self, tokens: int) -> tuple:
        if tokens > self.SMALL_TOKENS:
            return ("many", tokens, self.scale, self.MAX_CLUSTERS)
        clusters = TOP_K * tokens if tokens <= 2 else self.MAX_CLUSTERS
        return (tokens, self.CLUSTER, self.STAGES, self.scale, clusters)

    def compiled(self, tokens: int) -> bool:
        return self._key(tokens) in _compiled

    def warmup(self) -> None:
        """Compile every token count (outside graph capture).

        Runs in the model-level post-load hook, which the model loader calls
        under the model's default dtype (BF16): the logits name their FP32
        dtype, as `__call__` takes them."""
        device = self.w13.device
        for tokens in range(1, self.MAX_TOKENS + 1):
            self(
                torch.zeros(tokens, HIDDEN, device=device).to(torch.float8_e4m3fn),
                torch.full(
                    (tokens, HIDDEN // 32), 127, dtype=torch.uint8, device=device
                ),
                torch.zeros(tokens, EXPERTS, dtype=torch.float32, device=device),
            )

    def __call__(
        self,
        a1q: torch.Tensor,
        a1q_s: torch.Tensor,
        logits: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The routed experts of `T` tokens.

        Args:
            a1q: the tokens' MXFP8 codes [T, H], 1 <= T <= 32, 16-byte aligned.
            a1q_s: their UE8M0 scales [T, H / 32] (linear layout).
            logits: FP32 router logits [T, E].
            out: optional [T * 8, H] BF16 output for the rows.

        Returns:
            The unweighted BF16 rows [T * 8, H] in (token, k) order, the BF16
            weights [T, 8], the identity permutation [T, 8] and the expert ids
            [T, 8] (int32), as TRTLLM-Gen's unfinalized output.

        """
        t = a1q.shape[0]
        assert 1 <= t <= self.MAX_TOKENS and a1q.shape == (t, HIDDEN)
        assert a1q.is_contiguous() and a1q.data_ptr() % 16 == 0
        assert a1q_s.numel() == t * HIDDEN // 32 and a1q_s.is_contiguous()
        assert logits.dtype == torch.float32 and logits.shape == (t, EXPERTS)
        assert logits.is_contiguous()
        device = a1q.device
        if out is None:
            out = torch.empty(t * TOP_K, HIDDEN, dtype=torch.bfloat16, device=device)
        ids = torch.empty(t, TOP_K, dtype=torch.int32, device=device)
        weights = torch.empty(t, TOP_K, dtype=torch.bfloat16, device=device)
        x, xs = a1q.view(torch.uint8), a1q_s.view(torch.uint8)
        tail = (logits, self.bias, self.rows2, out, ids.view(-1), weights.view(-1))
        args: tuple
        if t > self.SMALL_TOKENS:
            template = self.token_maps[t - self.SMALL_TOKENS - 1]
            args = (self.maps, self.map_slots, template, self.w13_sf, self.w2_sf, x,
                    xs, *tail)  # fmt: skip
        else:
            args = (self.maps, self.w13_sf, self.w2_sf, x, xs, *tail)
        st = stream(device)
        key = self._key(t)
        if key not in _compiled:
            kernel: _MegaMxKernel | _MegaMxManyKernel
            if t > self.SMALL_TOKENS:
                kernel = _MegaMxManyKernel(t, self.scale, self.MAX_CLUSTERS)
            else:
                kernel = _MegaMxKernel(t, *key[1:])
            _compiled[key] = cute.compile(kernel, *(to_cute(a, 16) for a in args), st)
        _compiled[key](*(to_cute(a, 16) for a in args), st)
        return out, weights, self.identity[:t], ids
