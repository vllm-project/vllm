# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed experts of 1-32 decode tokens as one kernel on the TRTLLM-Gen NVFP4
weights as served: GLM-5.4 at TP4 (hidden 6144, intermediate 512 per rank,
256 experts, top-8).

1-4 tokens (`_MegaNvKernel`): `mega_moe_mx`'s small design on NVFP4
operands; 5-32 tokens: `_MegaNvManyKernel` (its many-token design, below).
An 8-CTA cluster takes
one distinct routed expert per slot; CTA r owns GEMM1 row tile r (64 linear +
64 gate rows of W13, the whole K) and GEMM2 tiles 6r..6r+5 (W2, K = 512). The
T tokens ride as the UMMA N columns (columns past T are zero or dropped).
Routing runs in the kernel as `mega_moe_mx` routes.

Both GEMMs are tcgen05 `kind::mxf4nvf4.block_scale.block16` UMMAs (M 128,
K 64, E2M1 x E2M1, UE4M3 scales per 16, FP32 accumulation) on the served
weights and their 128x4-interleaved scales, one 512-byte scale chunk per UMMA
for each operand. The inputs are the stock NVFP4 activation codes and their
linear E4M3 scales.

GEMM1's owner applies the stock gated epilogue (gate times the expert's
`output1_scale_gate_scalar`, SiLU, times the linear row times
`output1_scale_scalar`), so the hidden values carry the FC2 input's global
scale; each epilogue quadrant holds one 16-value block of a token's 64 hidden
values, quantizes it to NVFP4 (`sf = e4m3(amax / 6)`) and sends the codes and
scale to every CTA. GEMM2 rows times `output2_scale_scalar` are written BF16,
unweighted, in (token, k) order: the unfinalized output of
`trtllm_fp4_block_scale_moe(do_finalize=False)` with an identity permutation.

Dependents launch only at exit (as `mega_moe_mx`).
"""

from collections.abc import Callable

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
    redux,
    release_tmem,
    routing_add,
    routing_sigmoid,
    routing_weight,
    smem_desc,
    smem_words,
    store_shared_words,
    view,
    wait,
    wait_tmem,
)
from vllm.models.glm_loop.nvidia.ops.mega_moe_mx import (
    _SORT8,
    _bulk_commit,
    _bulk_wait_read,
    _cols,
    _commit,
    _interleaved_desc,
    _load_tokens,
    _ordered,
    _point_token_map,
    _popc,
    _shuffled_rows,
    _smem_or,
    _store_bf16,
    _weight_map,
)

TILE = 128  # rows per weight tile; K bytes per stage (256 E2M1 values)
COLS = 8  # UMMA N: the step's tokens
STAGE = TILE * TILE  # one K256 block of one 128-row weight tile
SFS = 4 * 512  # its four 128x4 E4M3 scale chunks, one per K64 UMMA
B_BYTES = COLS * TILE  # one K256 block of the tokens (one 128B swizzle atom)
HIDDEN, INTER, EXPERTS, TOP_K = 6144, 512, 256, 8
CLUSTER = 8
NK1 = HIDDEN // 256  # 24 GEMM1 K blocks
TILES1 = 2 * INTER // TILE  # 8 GEMM1 row tiles, one per CTA
TILES2 = HIDDEN // TILE  # 48 GEMM2 row tiles
NK2 = INTER // 256  # 2 GEMM2 K blocks
TPC = TILES2 // CLUSTER  # 6 GEMM2 tiles per CTA
EPI = 2  # first epilogue warp
SMEM = 232448  # per CTA
THREADS = 192
assert TILES1 == CLUSTER


@asm()
def _kblock_mma(d, a, b, sfa, sfa_src, sfb, sfb_src, accumulate, *, copy_b=True,
                cols=COLS, bstep=2, bsf_step=8):  # fmt: skip
    """Elected lane: copy the stage's four A (and, with `copy_b`, B) scale
    chunks to TMEM, then four K64 block-scaled UMMAs (N = `cols`) of one K256
    block into `d` (the first accumulates iff `accumulate`). The B descriptor
    advances `bstep` and its scale source `bsf_step` 16-byte units per UMMA."""
    # D FP32, A/B E2M1 K-major, UE4M3 scales, M = 128.
    idesc = (1 << 7) | (1 << 10) | ((cols >> 3) << 17) | ((TILE >> 4) << 24)
    cp = "tcgen05.cp.cta_group::1.32x128b.warpx4"
    mma = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16"
    code = [
        "{ .reg .pred e,p0,pt; .reg .b64 xa<4>,xb<4>,ca<4>,cb<4>;",
        ".reg .b32 i,ta<4>,tb<4>;",
        f"mov.b32 i,{idesc};",
        "elect.sync _|e,0xffffffff; setp.ne.b32 p0,$7,0; setp.eq.b32 pt,0,0;",
    ]
    for k in range(4):
        code.append(f"add.s64 ca{k},$4,{32 * k}; add.u32 ta{k},$3,{4 * k};")
        code.append(f"@e {cp} [ta{k}],ca{k};")
        if copy_b:
            code.append(f"add.s64 cb{k},$6,{bsf_step * k}; add.u32 tb{k},$5,{4 * k};")
            code.append(f"@e {cp} [tb{k}],cb{k};")
        else:
            code.append(f"add.u32 tb{k},$5,{4 * k};")
    for k in range(4):
        code.append(f"add.s64 xa{k},$1,{2 * k}; add.s64 xb{k},$2,{bstep * k};")
    for k in range(4):
        code.append(
            f"@e {mma} [$0],xa{k},xb{k},i,[ta{k}],[tb{k}],{'p0' if k == 0 else 'pt'};"
        )
    code.append("}")
    operands = (
        Uint32(d), Uint64(a), Uint64(b), Uint32(sfa), Uint64(sfa_src), Uint32(sfb),
        Uint64(sfb_src), Uint32(accumulate),
    )  # fmt: skip
    return "\n".join(code), "r,l,l,r,l,r,l,r,~{memory}", operands


@asm(Uint32, pure=True)
def _pack_e2m1(low, high):
    """E2M1 (round to nearest, satfinite) of `low` (low nibble) and `high`."""
    code = "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b,$2,$1; cvt.u32.u8 $0,b; }"
    return code, "=r,f,f", (low, high)


@asm((Uint32, Float32), pure=True)
def _nvfp4_scale(amax):
    """The E4M3 code of a 16-value NVFP4 block, sf = e4m3(amax / 6), and
    1 / float(sf) (0 for sf = 0)."""
    code = "{ .reg .f32 s; .reg .b16 p,f,g; .reg .b32 h; .reg .pred z; "
    code += "div.rn.f32 s,$2,0f40C00000; "
    code += "cvt.rn.satfinite.e4m3x2.f32 p,0f00000000,s; cvt.u32.u16 $0,p; "
    code += "cvt.rn.f16x2.e4m3x2 h,p; mov.b32 {f,g},h; cvt.f32.f16 s,f; "
    code += "setp.eq.f32 z,s,0f00000000; rcp.rn.f32 $1,s; @z mov.f32 $1,0f00000000; }"
    return code, "=r,=f,f", (amax,)


class _MegaNvKernel:
    def __init__(self, tokens: int, stages: int, scale: float, clusters: int):
        assert 1 <= tokens <= COLS
        self.T, self.stages, self.scale = tokens, stages, scale
        self.P = clusters
        self.NE = -(-TOP_K * tokens // self.P)
        NE = self.NE
        self.grid = self.P * CLUSTER
        self.col_acc1 = 0
        self.col_acc2 = NE * COLS
        self.col_sfb2 = -(-(self.col_acc2 + NE * COLS * TPC) // 32) * 32
        self.col_sfa = self.col_sfb2 + 2 * 4 * NK2 * 4
        # Stage scales alternate between two TMEM buffers: one thread issues
        # every copy and UMMA, in order.
        self.col_sfb1 = self.col_sfa + 32
        need = self.col_sfb1 + 32
        self.tmem_cols = 256 if need <= 256 else 512
        assert need <= self.tmem_cols, need
        off = 0

        def take(size, align=16):
            nonlocal off
            off = (off + align - 1) // align * align
            start = off
            off += size
            return start

        self.off_w = take(stages * STAGE, 1024)
        self.off_b1 = take(NK1 * B_BYTES, 1024)
        self.off_b2 = take(NE * NK2 * B_BYTES, 1024)
        self.off_sfa = take(stages * SFS, 128)
        # Token j's four scales of K64 step s at s * 128 + 16 j (a 512-byte
        # copy also reads rows 8..31 from the next steps: unused rows).
        self.off_sfb1 = take(NK1 * 4 * 128 + 512, 128)
        # Slot i's GEMM2 step (kb, k) is hidden tile 4 kb + k: scales at
        # (i * 8 + tile) * 128 + 16 j.
        self.off_sfb2 = take(NE * TILES1 * 128 + 512, 128)
        self.off_zero_end = off
        self.off_stage = take(tokens * 32)
        self.off_ssc = take(tokens * 4)
        self.off_picks = take(tokens * TOP_K * 4)
        self.off_mask = take(8 * 4)
        self.off_logits = take(tokens * EXPERTS * 4, 128)
        self.off_chosen = take(tokens * 32)
        self.bars = 2 * stages + 2 + NE * (2 + TPC)
        self.off_bar = take(self.bars * 8, 8)
        self.off_tmem = take(16)
        self.smem = off

    @cute.jit
    def __call__(
        self, maps: cute.Tensor, w13_sf: cute.Tensor, w2_sf: cute.Tensor,
        x: cute.Tensor, xs: cute.Tensor, logits: cute.Tensor, bias: cute.Tensor,
        rows2: cute.Tensor, g1: cute.Tensor, gc: cute.Tensor, g2: cute.Tensor,
        out: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor, st: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(
            maps,
            w13_sf,
            w2_sf,
            x,
            xs,
            logits,
            bias,
            rows2,
            g1,
            gc,
            g2,
            out,
            ids,
            weights,
        ).launch(
            grid=(self.grid, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(CLUSTER, 1, 1),
            smem=self.smem + 1024,
            stream=st,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self, maps: cute.Tensor, w13_sf: cute.Tensor, w2_sf: cute.Tensor,
        x: cute.Tensor, xs: cute.Tensor, logits: cute.Tensor, bias: cute.Tensor,
        rows2: cute.Tensor, g1: cute.Tensor, gc: cute.Tensor, g2: cute.Tensor,
        out: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor,
    ):  # fmt: skip
        T, stages, NE = self.T, self.stages, self.NE
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster = cta // CLUSTER

        sm = alloc(cutlass.utils.SmemAllocator(), Uint8, self.smem, 1024)
        bars = view(sm.iterator, self.off_bar, Uint64, self.bars)
        full = bars.iterator
        empty = full + stages
        b_ready = empty + stages
        slots = b_ready + 1  # per slot: acc1, hrecv, acc2 x TPC
        lbar = slots + NE * (2 + TPC)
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
                sb = slots + i * (2 + TPC)
                cute.arch.mbarrier_init(sb, 1)
                cute.arch.mbarrier_init(sb + 1, 1)
                for t in cutlass.range_constexpr(TPC):
                    cute.arch.mbarrier_init(sb + 2 + t, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(sb + 1, CLUSTER * T * 48)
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
            copy_g2s(
                sm.iterator + self.off_logits, logits.iterator, T * EXPERTS * 4, lbar
            )
        for token in cutlass.range_constexpr(T):
            if warp == token % (THREADS // 32):
                self.route(sm, lbar, offsets, picks, mask, ids, weights, token, lane,
                           cta)  # fmt: skip
        cute.arch.sync_threads()
        exps = cute.make_rmem_tensor(cute.make_layout((NE,)), Int32)
        for i in cutlass.range_constexpr(NE):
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
            self.body(sm, tmem, maps, w13_sf, w2_sf, x, xs, rows2, g1, gc, g2, out,
                      picks, exps, warp, lane, tid, rank, full, empty, b_ready,
                      slots)  # fmt: skip
        release_tmem(tmem, self.tmem_cols, warp, 1)

    @cute.jit
    def route(self, sm, lbar, offsets, picks, mask, ids, weights, token, lane, cta):
        """Top-8 of `token` as `mega_moe_mx` routes (TRTLLM-Gen DeepSeekV3)."""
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
    def body(self, sm, tmem, maps, w13_sf, w2_sf, x, xs, rows2, g1, gc, g2, out,
             picks, exps, warp, lane, tid, rank, full, empty, b_ready,
             slots):  # fmt: skip
        if warp == 0:
            if lane == 0:
                self.produce(sm, maps, w13_sf, w2_sf, exps, rank, full, empty)
        elif warp == 1:
            self.mma(sm, tmem, exps, full, empty, b_ready, slots)
        else:
            self.epilogue(sm, tmem, x, xs, rows2, g1, gc, g2, out, picks, exps, warp,
                          lane, tid - EPI * 32, rank, b_ready, slots)  # fmt: skip
        if warp < EPI:
            cute.arch.cluster_wait()

    @cute.jit
    def load_stage(self, sm, maps, w13_sf, w2_sf, expert, n, gemm2, m, rank, full,
                   empty):  # fmt: skip
        stages = self.stages
        slot = n % stages
        if n >= stages:
            wait(empty + slot, ((n // stages) - 1) % 2, scope="cta")
        cute.arch.mbarrier_arrive_and_expect_tx(full + slot, STAGE + SFS)
        dst = sm.iterator + self.off_w + slot * STAGE
        sfdst = sm.iterator + self.off_sfa + slot * SFS
        if gemm2:
            t2 = rank * TPC + m // NK2
            kb2 = m % NK2
            load_tma3(dst, maps.iterator + 128, full + slot,
                      Int32(expert * HIDDEN + t2 * TILE), Int32(kb2))  # fmt: skip
            src = w2_sf.iterator + ((Int64(expert) * TILES2 + t2) * NK2 + kb2) * SFS
            copy_bulk(sfdst, src, full + slot, SFS)
        else:
            load_tma3(dst, maps.iterator, full + slot,
                      Int32(expert * (2 * INTER) + rank * TILE), Int32(m))  # fmt: skip
            src = w13_sf.iterator + ((Int64(expert) * TILES1 + rank) * NK1 + m) * SFS
            copy_bulk(sfdst, src, full + slot, SFS)

    @cute.jit
    def produce(self, sm, maps, w13_sf, w2_sf, exps, rank, full, empty):
        """Ring order: GEMM1 of every slot, then GEMM2 of every slot."""
        NE = self.NE
        na = self.active(exps)
        for i in cutlass.range_constexpr(NE):
            expert = exps[i]
            if expert >= 0:
                for m in cutlass.range(NK1, unroll=1):
                    self.load_stage(sm, maps, w13_sf, w2_sf, expert, i * NK1 + m,
                                    False, m, rank, full, empty)  # fmt: skip
        for i in cutlass.range_constexpr(NE):
            expert = exps[i]
            if expert >= 0:
                for m in cutlass.range(NK2 * TPC, unroll=1):
                    n = na * NK1 + i * (NK2 * TPC) + m
                    self.load_stage(sm, maps, w13_sf, w2_sf, expert, n, True, m,
                                    rank, full, empty)  # fmt: skip

    @cute.jit
    def mma(self, sm, tmem, exps, full, empty, b_ready, slots):
        stages, NE = self.stages, self.NE
        adesc = smem_desc(sm.iterator + self.off_w, True)
        b1desc = smem_desc(sm.iterator + self.off_b1, True)
        b2desc = smem_desc(sm.iterator + self.off_b2, True)
        sfa_desc = smem_desc(sm.iterator + self.off_sfa, False)
        sfb1_desc = smem_desc(sm.iterator + self.off_sfb1, False)
        sfb2_desc = smem_desc(sm.iterator + self.off_sfb2, False)
        wait_tmem(b_ready, 0, scope="cta")
        for i in cutlass.range_constexpr(NE):
            if exps[i] >= 0:
                for m in cutlass.range(NK1, unroll=1):
                    n = i * NK1 + m
                    slot = n % stages
                    wait_tmem(full + slot, (n // stages) % 2, scope="cta")
                    _kblock_mma(
                        tmem + self.col_acc1 + COLS * i,
                        adesc + ((slot * STAGE) >> 4),
                        b1desc + ((m * B_BYTES) >> 4),
                        tmem + self.col_sfa + 16 * (n % 2),
                        sfa_desc + ((slot * SFS) >> 4),
                        tmem + self.col_sfb1 + 16 * (n % 2),
                        sfb1_desc + ((m * 4 * 128) >> 4),
                        Uint32(m > 0),
                    )
                    _commit(empty + slot)
                    cute.arch.sync_warp()
                _commit(slots + i * (2 + TPC))
        na = self.active(exps)
        for i in cutlass.range_constexpr(NE):
            if exps[i] >= 0:
                sb = slots + i * (2 + TPC)
                wait_tmem(sb + 1, 0)
                for m in cutlass.range(NK2 * TPC, unroll=1):
                    n = na * NK1 + i * (NK2 * TPC) + m
                    slot = n % stages
                    kb2 = m % NK2
                    wait_tmem(full + slot, (n // stages) % 2, scope="cta")
                    # The slot's B scales go to TMEM with its first tile.
                    sfb = tmem + self.col_sfb2 + 16 * ((i % 2) * NK2 + kb2)
                    if m < NK2:
                        _kblock_mma(
                            tmem + self.col_acc2 + COLS * (i * TPC + m // NK2),
                            adesc + ((slot * STAGE) >> 4),
                            b2desc + (((i * NK2 + kb2) * B_BYTES) >> 4),
                            tmem + self.col_sfa + 16 * (n % 2),
                            sfa_desc + ((slot * SFS) >> 4),
                            sfb,
                            sfb2_desc + (((i * TILES1 + 4 * kb2) * 128) >> 4),
                            Uint32(kb2 > 0),
                        )
                    else:
                        _kblock_mma(
                            tmem + self.col_acc2 + COLS * (i * TPC + m // NK2),
                            adesc + ((slot * STAGE) >> 4),
                            b2desc + (((i * NK2 + kb2) * B_BYTES) >> 4),
                            tmem + self.col_sfa + 16 * (n % 2),
                            sfa_desc + ((slot * SFS) >> 4),
                            sfb,
                            sfb2_desc,
                            Uint32(kb2 > 0),
                            copy_b=False,
                        )
                    _commit(empty + slot)
                    if kb2 == NK2 - 1:
                        _commit(sb + 2 + m // NK2)
                    cute.arch.sync_warp()

    @cute.jit
    def epilogue(self, sm, tmem, x, xs, rows2, g1, gc, g2, out, picks, exps, warp,
                 lane, e, rank, b_ready, slots):  # fmt: skip
        T, NE = self.T, self.NE
        quadrant = warp % 4
        row = quadrant * 32 + lane
        tl = tmem + (Uint32(quadrant * 32) << 16)

        # The tokens' NVFP4 codes (128B-swizzled B tiles) and scales.
        items = NK1 * T * 8
        for i in cutlass.range_constexpr(-(-items // 128)):
            it = i * 128 + e
            if it < items:
                c = it % 8
                j = (it // 8) % T
                b = it // (8 * T)
                src = x.iterator + (j * (HIDDEN // 2) + b * TILE + c * 16)
                got = load_words(src, count=4, mutable=True)
                dst = sm.iterator + (self.off_b1 + b * B_BYTES + j * TILE
                                     + ((c ^ j) * 16))  # fmt: skip
                store_shared_words(dst, got)
        items = NK1 * 4 * T
        for i in cutlass.range_constexpr(-(-items // 128)):
            it = i * 128 + e
            if it < items:
                j = it % T
                s = it // T
                src = xs.iterator + (j * (HIDDEN // 16) + s * 4)
                got = load_words(src, count=1, mutable=True)
                dst = sm.iterator + (self.off_sfb1 + s * 128 + j * 16)
                store_shared_words(dst, got)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(b_ready)

        kpos = cute.make_rmem_tensor(cute.make_layout((NE * COLS,)), Int32)
        for i in cutlass.range_constexpr(NE):
            for j in cutlass.range_constexpr(T):
                kpos[i * COLS + j] = Int32(-1)
                for k in cutlass.range_constexpr(TOP_K):
                    if picks[j * TOP_K + k] == exps[i]:
                        kpos[i * COLS + j] = Int32(k)

        for i in cutlass.range_constexpr(NE):
            expert = exps[i]
            if expert >= 0:
                sb = slots + i * (2 + TPC)
                wait_tmem(sb, 0, scope="cta")
                got = load_tmem(tl + self.col_acc1 + COLS * i, count=COLS)
                if i == 0:
                    cute.arch.cluster_wait()
                self.hidden(sm, got, g1[expert], gc[expert], lane, quadrant, e, rank,
                            sb + 1, i)  # fmt: skip

        for i in cutlass.range_constexpr(NE):
            expert = exps[i]
            if expert >= 0:
                sb = slots + i * (2 + TPC)
                scale2 = g2[expert]
                for t in cutlass.range_constexpr(TPC):
                    t2 = rank * TPC + t
                    wait_tmem(sb + 2 + t, 0, scope="cta")
                    vals = load_tmem(
                        tl + self.col_acc2 + COLS * (i * TPC + t), count=COLS
                    )
                    logical = Int64(t2 * TILE) + Int64(rows2[row])
                    for j in cutlass.range_constexpr(T):
                        if kpos[i * COLS + j] >= 0:
                            _store_bf16(
                                out.iterator
                                + (
                                    Int64(j * TOP_K + kpos[i * COLS + j]) * HIDDEN
                                    + logical
                                ),
                                vals[j] * scale2,
                            )

    @cute.jit
    def hidden(self, sm, acc, scale_gate, scale_c, lane, quadrant, e, tile, hrecv,
               i):  # fmt: skip
        """SwiGLU of this row tile (lane l < 8 mod 16: linear row of hidden
        value 16 q + 2 (l % 8) + l // 16 % 2, lane l + 8 its gate row): one
        NVFP4 block per quadrant and token, sent with its scale to every CTA as
        slot i's hidden K block tile // 4, bytes 32 (tile % 4).."""
        T = self.T
        up_lane = lane % 16 < 8
        for j in cutlass.range_constexpr(T):
            other = cute.arch.shuffle_sync_bfly(acc[j], offset=8)
            g = other
            u = acc[j]
            if not up_lane:
                g = acc[j]
                u = other
            g = g * scale_gate
            a = g / (Float32(1.0) + cute.math.exp(-g)) * (u * scale_c)
            magnitude = cute.arch.fmax(a, -a)
            if not up_lane:
                magnitude = Float32(0.0)
            sf, inverse = _nvfp4_scale(bits_float(redux(float_bits(magnitude), "max")))
            odd = cute.arch.shuffle_sync(a, lane + 16)
            if lane < 8:
                byte = _pack_e2m1(a * inverse, odd * inverse)
                sm[self.off_stage + j * 32 + quadrant * 8 + lane] = Uint8(byte)
            if lane == 0:
                sm[self.off_ssc + j * 4 + quadrant] = Uint8(sf)
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        # Item (peer, token, half): 16 hidden bytes to K block tile // 4, chunk
        # 2 (tile % 4) + half of row `token` (128B swizzle).
        items = CLUSTER * T * 2
        for it0 in cutlass.range_constexpr(-(-items // 128)):
            it = it0 * 128 + e
            if it < items:
                h = it % 2
                j = (it // 2) % T
                peer = it // (2 * T)
                got = smem_words(sm.iterator + self.off_stage + j * 32 + h * 16)
                c = 2 * (tile % 4) + h
                offset = (self.off_b2 + (i * NK2 + tile // 4) * B_BYTES + j * TILE
                          + ((c ^ j) * 16))  # fmt: skip
                dst = cute.recast_ptr(sm.iterator + cute.assume(offset, divby=16),
                                      dtype=Uint32)  # fmt: skip
                store_async_dsmem(dst, got, hrecv, peer)
        items = CLUSTER * T
        for it0 in cutlass.range_constexpr(-(-items // 128)):
            it = it0 * 128 + e
            if it < items:
                j = it % T
                peer = it // T
                word = load_words(
                    sm.iterator + self.off_ssc + j * 4, count=1, shared=True
                )[0]
                offset = self.off_sfb2 + ((i * TILES1 + tile) * 128) + j * 16
                dst = cute.recast_ptr(sm.iterator + cute.assume(offset, divby=16),
                                      dtype=Uint32)  # fmt: skip
                store_async_dsmem(dst, (word, Uint32(0), Uint32(0), Uint32(0)), hrecv,
                                  peer)  # fmt: skip


class _MegaNvManyKernel:
    """9-32 tokens (`mega_moe_mx._MegaMxManyKernel`'s design on NVFP4 at TP4):
    P clusters; CTA r routes tokens r ceil(T/8).. and sends the picks to its
    peers; cluster c takes the distinct experts c, c + P, ... in a runtime
    slot loop with the ring ordered G1(0), G1(1), G2(0), G1(2), G2(1), ...,
    so a slot's hidden exchange hides under the next slot's GEMM1. CTA r owns
    GEMM1 row tile r (the whole K: no partial exchange) and GEMM2 tiles
    6r..6r+5. The tokens' K block streams by TMA beside each GEMM1 weight
    stage (rows past T zero-filled); their scales are staged once per launch
    and copied to TMEM per stage. The GEMM1 accumulator and the hidden
    operand and scales are double-buffered across slots: an owner reuses a
    hidden buffer once all 8 CTAs report that slot's GEMM2 done."""

    KB = NK1  # 24 GEMM1 K blocks per CTA and slot
    G2N = NK2 * TPC  # 12 GEMM2 ring stages per slot
    SMEM_LIMIT = SMEM - 1024

    def __init__(self, tokens: int, scale: float, clusters: int, max_stages: int):
        assert 5 <= tokens <= 32
        self.T, self.scale, self.P = tokens, scale, clusters
        self.COLS = COLS = _cols(tokens)
        self.TPR = -(-tokens // CLUSTER)  # tokens routed per CTA
        self.BB = COLS * TILE  # one K256 block of the tokens
        # TMEM: acc1 x2, acc2 (TPC tiles), GEMM2 B scales x2, A / B stage scales x2.
        self.col_acc1 = 0
        self.col_acc2 = 2 * COLS
        self.col_sfb2 = -(-(2 + TPC) * COLS // 32) * 32
        self.col_sfa = self.col_sfb2 + 2 * NK2 * 16
        self.col_sfb1 = self.col_sfa + 32
        need = self.col_sfb1 + 32
        self.tmem_cols = 256 if need <= 256 else 512
        assert need <= self.tmem_cols, need
        stages = max_stages
        while self._layout(stages)[0] > self.SMEM_LIMIT:
            stages -= 1
        self.stages = stages
        self.smem, self.off = self._layout(stages)
        assert stages * STAGE >= self.TPR * EXPERTS * 4

    def _layout(self, stages):
        off = 0
        offs = {}

        def take(name, size, align=16):
            nonlocal off
            off = (off + align - 1) // align * align
            offs[name] = off
            off += size

        COLS = self.COLS
        take("w", stages * STAGE, 1024)
        take("b1", stages * self.BB, 1024)
        take("sfa", stages * SFS, 128)
        take("b2", 2 * NK2 * self.BB, 1024)
        # GEMM1 B scales: token j of K64 step s at s * 512 + 16 j.
        take("sfb1", NK1 * 4 * 512, 128)
        # GEMM2 B scales: buffer b, hidden tile t (step (t // 4, t % 4)):
        # token j at (b * 8 + t) * 512 + 16 j.
        take("sfb2", 2 * TILES1 * 512, 128)
        # Owner stage: codes [half][token] x 16 B, then scale lines [token] x 16 B.
        take("stage", 48 * COLS, 128)
        offs["zero_end"] = off
        take("picks", self.T * TOP_K * 4)
        take("rscr", self.TPR * 2 * TOP_K * 4)
        take("mask", 8 * 4)
        take("list", EXPERTS * 4 + 16)
        take("kpos", 2 * 32 * 4)
        take("bar", self.nbars(stages) * 8, 8)
        take("tmem", 16)
        return off, offs

    def nbars(self, stages):
        # full, empty, acc1 full/empty x2, hrecv x2, b2free x2, acc2 full x TPC,
        # acc2 empty, picks, logits.
        return 2 * stages + 4 + 2 + 2 + TPC + 1 + 2

    def hbytes(self):
        """Hidden bytes each CTA receives per slot: 8 owners x (codes + scales)."""
        return TILES1 * 48 * self.COLS

    @cute.jit
    def __call__(
        self, maps: cute.Tensor, slots: cute.Tensor, template: cute.Tensor,
        w13_sf: cute.Tensor, w2_sf: cute.Tensor, x: cute.Tensor, xs: cute.Tensor,
        logits: cute.Tensor, bias: cute.Tensor, rows2: cute.Tensor, g1: cute.Tensor,
        gc: cute.Tensor, g2: cute.Tensor, out: cute.Tensor, ids: cute.Tensor,
        weights: cute.Tensor, st: cuda.CUstream,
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
            g1,
            gc,
            g2,
            out,
            ids,
            weights,
        ).launch(  # fmt: skip
            grid=(self.P * CLUSTER, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(CLUSTER, 1, 1),
            smem=self.smem + 1024,
            stream=st,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self, maps: cute.Tensor, slots: cute.Tensor, template: cute.Tensor,
        w13_sf: cute.Tensor, w2_sf: cute.Tensor, x: cute.Tensor, xs: cute.Tensor,
        logits: cute.Tensor, bias: cute.Tensor, rows2: cute.Tensor, g1: cute.Tensor,
        gc: cute.Tensor, g2: cute.Tensor, out: cute.Tensor, ids: cute.Tensor,
        weights: cute.Tensor,
    ):  # fmt: skip
        T, TPR, stages, o = self.T, self.TPR, self.stages, self.off
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster = cta // CLUSTER
        xmap = slots.iterator + cta * 128

        sm = alloc(cutlass.utils.SmemAllocator(), Uint8, self.smem, 1024)
        bars = view(sm.iterator, o["bar"], Uint64, self.nbars(stages))
        full = bars.iterator
        empty = full + stages
        acc1_full = empty + stages
        acc1_empty = acc1_full + 2
        hrecv = acc1_empty + 2
        b2free = hrecv + 2
        acc2_full = b2free + 2
        acc2_empty = acc2_full + TPC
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
                cute.arch.mbarrier_init(b2free + b, CLUSTER)
                cute.arch.mbarrier_arrive_and_expect_tx(hrecv + b, self.hbytes())
            for t in cutlass.range_constexpr(TPC):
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
        self.stage_sfb1(sm, xs, tid)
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
                    self.produce(sm, maps, xmap, w13_sf, w2_sf, dlist, n, cluster,
                                 rank, full, empty)  # fmt: skip
            elif warp == 1:
                self.mma(sm, tmem, n, full, empty, acc1_full, acc1_empty, hrecv,
                         acc2_full, acc2_empty)  # fmt: skip
            else:
                self.epilogue(sm, tmem, rows2, g1, gc, g2, out, picks, dlist, n,
                              cluster, warp, lane, tid - EPI * 32, rank, acc1_full,
                              acc1_empty, hrecv, b2free, acc2_full,
                              acc2_empty)  # fmt: skip
        release_tmem(tmem, self.tmem_cols, warp, 1)

    @cute.jit
    def route(self, sm, lbar, offsets, w, token, lane, cta, ids, weights):
        """`_MegaNvKernel.route` of one token; the picks and scores land in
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
            if cta < CLUSTER:
                wt = routing_weight(my_score, total, Float32(self.scale))
                weights[token * TOP_K + lane] = BFloat16(wt)
                ids[token * TOP_K + lane] = scr[lane]

    @cute.jit
    def stage_sfb1(self, sm, xs, tid):
        """GEMM1 B scales (token j of K64 step s at s * 512 + 16 j), all loads
        in flight at once."""
        T = self.T
        items = NK1 * 4 * T
        n = -(-items // THREADS)
        got = cute.make_rmem_tensor(cute.make_layout((n,)), Uint32)
        for i in cutlass.range_constexpr(n):
            it = i * THREADS + tid
            if it < items:
                j = it % T
                s = it // T
                src = xs.iterator + (j * (HIDDEN // 16) + s * 4)
                got[i] = load_words(src, count=1, mutable=True)[0]
        for i in cutlass.range_constexpr(n):
            it = i * THREADS + tid
            if it < items:
                j = it % T
                s = it // T
                dst = sm.iterator + (self.off["sfb1"] + s * 512 + j * 16)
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
            for peer in cutlass.range_constexpr(CLUSTER):
                store_async_dsmem(dst, Uint32(pick), rbar, peer)

    @cute.jit
    def produce(self, sm, maps, xmap, w13_sf, w2_sf, dlist, n, cluster, rank, full,
                empty):  # fmt: skip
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
                        full + slot, STAGE + SFS + BB
                    )
                    load_tma3(
                        sm.iterator + o["w"] + slot * STAGE, maps.iterator, full + slot,
                        Int32(expert * (2 * INTER) + rank * TILE), Int32(k),
                    )  # fmt: skip
                    src = (
                        w13_sf.iterator
                        + ((Int64(expert) * TILES1 + rank) * NK1 + k) * SFS
                    )
                    copy_bulk(
                        sm.iterator + o["sfa"] + slot * SFS, src, full + slot, SFS
                    )
                    _load_tokens(
                        sm.iterator + o["b1"] + slot * BB, xmap, full + slot, k
                    )
            if p >= 1:
                expert = dlist[cluster + (p - 1) * self.P]
                base = (p + 1 if p < n else n) * KB + (p - 1) * G2N
                for m in cutlass.range(G2N, unroll=1):
                    r = base + m
                    slot = r % stages
                    if r >= stages:
                        wait(empty + slot, ((r // stages) - 1) % 2, scope="cta")
                    cute.arch.mbarrier_arrive_and_expect_tx(full + slot, STAGE + SFS)
                    t2 = rank * TPC + m // NK2
                    kb2 = m % NK2
                    load_tma3(
                        sm.iterator + o["w"] + slot * STAGE, maps.iterator + 128,
                        full + slot, Int32(expert * HIDDEN + t2 * TILE), Int32(kb2),
                    )  # fmt: skip
                    src = (
                        w2_sf.iterator
                        + ((Int64(expert) * TILES2 + t2) * NK2 + kb2) * SFS
                    )
                    copy_bulk(
                        sm.iterator + o["sfa"] + slot * SFS, src, full + slot, SFS
                    )

    @cute.jit
    def mma(self, sm, tmem, n, full, empty, acc1_full, acc1_empty, hrecv, acc2_full,
            acc2_empty):  # fmt: skip
        stages, o, BB, COLS = self.stages, self.off, self.BB, self.COLS
        KB, G2N = self.KB, self.G2N
        lane = cute.arch.lane_idx()
        adesc = smem_desc(sm.iterator + o["w"], True)
        b1desc = smem_desc(sm.iterator + o["b1"], True)
        b2desc = _interleaved_desc(sm.iterator + o["b2"], COLS * 16)
        sfa_desc = smem_desc(sm.iterator + o["sfa"], False)
        sfb1_desc = smem_desc(sm.iterator + o["sfb1"], False)
        sfb2_desc = smem_desc(sm.iterator + o["sfb2"], False)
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
                        tmem + self.col_acc1 + COLS * b,
                        adesc + ((slot * STAGE) >> 4),
                        b1desc + ((slot * BB) >> 4),
                        tmem + self.col_sfa + 16 * (r % 2),
                        sfa_desc + ((slot * SFS) >> 4),
                        tmem + self.col_sfb1 + 16 * (r % 2),
                        sfb1_desc + ((k * 4 * 512) >> 4),
                        Uint32(k > 0), cols=COLS, bsf_step=32,
                    )  # fmt: skip
                    _commit(empty + slot)
                    cute.arch.sync_warp()
                _commit(acc1_full + b)
            if p >= 1:
                s = p - 1
                b = s % 2
                wait_tmem(hrecv + b, (s // 2) % 2)
                if lane == 0:  # noqa: SIM102
                    if s + 2 < n:
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            hrecv + b, self.hbytes()
                        )
                if s >= 1:
                    wait_tmem(acc2_empty, (s - 1) % 2, scope="cta")
                base = (p + 1 if p < n else n) * KB + s * G2N
                for m in cutlass.range(G2N, unroll=1):
                    r = base + m
                    slot = r % stages
                    kb2 = m % NK2
                    wait_tmem(full + slot, (r // stages) % 2, scope="cta")
                    sfb = tmem + self.col_sfb2 + 16 * (b * NK2 + kb2)
                    if m < NK2:
                        _kblock_mma(
                            tmem + self.col_acc2 + COLS * (m // NK2),
                            adesc + ((slot * STAGE) >> 4),
                            b2desc + (((b * NK2 + kb2) * BB) >> 4),
                            tmem + self.col_sfa + 16 * (r % 2),
                            sfa_desc + ((slot * SFS) >> 4),
                            sfb,
                            sfb2_desc + (((b * TILES1 + 4 * kb2) * 512) >> 4),
                            Uint32(kb2 > 0), cols=COLS, bstep=2 * COLS, bsf_step=32,
                        )  # fmt: skip
                    else:
                        _kblock_mma(
                            tmem + self.col_acc2 + COLS * (m // NK2),
                            adesc + ((slot * STAGE) >> 4),
                            b2desc + (((b * NK2 + kb2) * BB) >> 4),
                            tmem + self.col_sfa + 16 * (r % 2),
                            sfa_desc + ((slot * SFS) >> 4),
                            sfb,
                            sfb2_desc,
                            Uint32(kb2 > 0), copy_b=False, cols=COLS,
                            bstep=2 * COLS,
                        )  # fmt: skip
                    _commit(empty + slot)
                    if kb2 == NK2 - 1:
                        _commit(acc2_full + m // NK2)
                    cute.arch.sync_warp()

    @cute.jit
    def epilogue(self, sm, tmem, rows2, g1, gc, g2, out, picks, dlist, n, cluster,
                 warp, lane, e, rank, acc1_full, acc1_empty, hrecv, b2free,
                 acc2_full, acc2_empty):  # fmt: skip
        T, COLS, o = self.T, self.COLS, self.off
        quadrant = warp % 4
        row = quadrant * 32 + lane
        tl = tmem + (Uint32(quadrant * 32) << 16)
        kpos = view(sm.iterator, o["kpos"], Int32, 64)
        for p in cutlass.range(n + 1, unroll=1):
            if p < n:
                b = p % 2
                expert = dlist[cluster + p * self.P]
                wait_tmem(acc1_full + b, (p // 2) % 2, scope="cta")
                got = load_tmem(tl + self.col_acc1 + COLS * b, count=COLS)
                fence_tmem(before=True)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(acc1_empty + b)
                if p >= 2:
                    wait(b2free + b, ((p - 2) // 2) % 2)
                self.hidden(sm, got, g1[expert], gc[expert], lane, quadrant, e, rank,
                            hrecv + b, b)  # fmt: skip
            if p >= 1:
                s = p - 1
                b = s % 2
                expert = dlist[cluster + s * self.P]
                scale2 = g2[expert]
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
                for t in cutlass.range_constexpr(TPC):
                    wait_tmem(acc2_full + t, s % 2, scope="cta")
                    if cutlass.const_expr(t == TPC - 1):  # noqa: SIM102
                        # Hidden buffer b is free at every owner once all 8
                        # CTAs' GEMM2 of slot s is done.
                        if e == 0:  # noqa: SIM102
                            if s + 2 < n:
                                for peer in cutlass.range_constexpr(CLUSTER):
                                    cute.arch.mbarrier_arrive(
                                        b2free + b, peer, relaxed=True,
                                        scope=nvvm.MemScopeKind.CLUSTER,
                                    )  # fmt: skip
                    vals = load_tmem(tl + self.col_acc2 + COLS * t, count=COLS)
                    logical = Int64((rank * TPC + t) * TILE) + Int64(rows2[row])
                    for j in cutlass.range_constexpr(T):
                        if kr[j] >= 0:
                            _store_bf16(
                                out.iterator
                                + (Int64(j * TOP_K + kr[j]) * HIDDEN + logical),
                                vals[j] * scale2,
                            )
                fence_tmem(before=True)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(acc2_empty)

    @cute.jit
    def hidden(self, sm, acc, scale_gate, scale_c, lane, quadrant, e, tile, hrecv,
               b):  # fmt: skip
        """`_MegaNvKernel.hidden`'s math for every token; the owner stage holds
        the codes as `[half][token]` 16-byte chunks (half h: quadrants 2 h, 2 h +
        1) and a 16-byte scale line per token, then 2 bulk copies per peer send
        them to its hidden buffer b (codes: K block tile // 4, chunks
        2 (tile % 4) + h; scales: tile's line block)."""
        T, COLS, o = self.T, self.COLS, self.off
        if e < CLUSTER:
            _bulk_wait_read()  # the previous slot's copies have read the stage
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        up_lane = lane % 16 < 8
        for j in cutlass.range_constexpr(T):
            other = cute.arch.shuffle_sync_bfly(acc[j], offset=8)
            g = other
            u = acc[j]
            if not up_lane:
                g = acc[j]
                u = other
            g = g * scale_gate
            a = g / (Float32(1.0) + cute.math.exp(-g)) * (u * scale_c)
            magnitude = cute.arch.fmax(a, -a)
            if not up_lane:
                magnitude = Float32(0.0)
            sf, inverse = _nvfp4_scale(bits_float(redux(float_bits(magnitude), "max")))
            odd = cute.arch.shuffle_sync(a, lane + 16)
            if lane < 8:
                byte = _pack_e2m1(a * inverse, odd * inverse)
                at = (quadrant // 2 * COLS + j) * 16 + 8 * (quadrant % 2) + lane
                sm[o["stage"] + at] = Uint8(byte)
            if lane == 0:
                sm[o["stage"] + 32 * COLS + j * 16 + quadrant] = Uint8(sf)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier(barrier_id=1, number_of_threads=128)
        if e < CLUSTER:
            dst = o["b2"] + (b * NK2 + tile // 4) * self.BB + 2 * (tile % 4) * COLS * 16
            copy_s2cluster(sm.iterator + dst, sm.iterator + o["stage"], hrecv, e,
                           size=32 * COLS)  # fmt: skip
            dst = o["sfb2"] + (b * TILES1 + tile) * 512
            copy_s2cluster(sm.iterator + dst, sm.iterator + o["stage"] + 32 * COLS,
                           hrecv, e, size=16 * COLS)  # fmt: skip
            _bulk_commit()


def _token_maps(base: torch.Tensor, counts) -> torch.Tensor:
    """Per token count T: packed E2M1 [T, H / 2] as (128 K bytes, T rows,
    H / 256 blocks) in boxes of `_cols(T)` rows (rows past T zero-filled). The
    global address (`base`) is a placeholder each launch replaces."""
    specs = [
        (
            base.data_ptr(),
            cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
            (TILE, t, NK1),
            (HIDDEN // 2, TILE),
            (TILE, _cols(t), 1),
            cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
            cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        )
        for t in counts
    ]
    return tensor_maps(specs, base.device)


_compiled: dict[tuple, Callable] = {}


def _layout_matches() -> bool:
    """Whether the served NVFP4 weights' row orders are the ones the kernel
    assumes (as `mega_moe_mx._layout_matches`, at intermediate 512): W13 row r
    of tile t is linear row 64 t + i(r) for r % 16 < 8, else that gate row;
    W2 rows are shuffled identically within every 128-row tile."""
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
    """Whether `MegaNv` handles these served NVFP4 experts: GLM-5.4's TP4
    shapes (all 256 experts on the rank), top-8, on an SM100-family GPU."""
    return (
        w13.is_cuda
        and torch.cuda.get_device_capability(w13.device)[0] == 10
        and w13.dtype == w2.dtype == torch.uint8
        and tuple(w13.shape) == (EXPERTS, 2 * INTER, HIDDEN // 2)
        and tuple(w2.shape) == (EXPERTS, HIDDEN, INTER // 2)
        and w13.is_contiguous()
        and w2.is_contiguous()
        and w13_sf.element_size() == w2_sf.element_size() == 1
        and w13_sf.numel() == EXPERTS * 2 * INTER * HIDDEN // 16
        and w2_sf.numel() == EXPERTS * HIDDEN * INTER // 16
        and w13_sf.is_contiguous()
        and w2_sf.is_contiguous()
        and top_k == TOP_K
    )


class MegaNv:
    """GLM-5.4's TP4 NVFP4 routed experts as one kernel per decode step of 1-8
    tokens.

    Args:
        w13: packed E2M1 [E, 2I, H / 2] as the TRTLLM-Gen NVFP4 shuffle leaves it.
        w13_sf: its E4M3 scales (128x4 interleaved).
        w2: packed E2M1 [E, H, I / 2], likewise.
        w2_sf: its E4M3 scales.
        bias: the routing correction bias [E].
        gate_scale: FP32 [E] GEMM1 gate dequant (`output1_scale_gate_scalar`).
        linear_scale: FP32 [E] GEMM1 linear scale (`output1_scale_scalar`).
        out_scale: FP32 [E] GEMM2 dequant (`output2_scale_scalar`).
        scale: the routed scaling factor.

    Raises:
        ValueError: the experts are not ones `supported` accepts.

    """

    MAX_CLUSTERS = 15
    # `_MegaNvKernel` up to here (faster at 1-4 tokens), `_MegaNvManyKernel` above.
    SMALL_TOKENS = 4
    MAX_TOKENS = 32
    # Steps of up to this many tokens take the kernel in serving: at 24-32
    # tokens stock TRTLLM-Gen is faster (GB300: 117 / 147 vs 113 / 133 us).
    SERVE_TOKENS = 16
    # Derived from the experts' tensors in `__init__` (`_derived`).
    bias: torch.Tensor
    g1: torch.Tensor
    gc: torch.Tensor
    g2: torch.Tensor
    w13_sf: torch.Tensor
    w2_sf: torch.Tensor
    MAX_STAGES = 12

    def __init__(self, w13, w13_sf, w2, w2_sf, bias, gate_scale, linear_scale,
                 out_scale, *, scale: float):  # fmt: skip
        if not supported(w13, w13_sf, w2, w2_sf, TOP_K) or bias.numel() != EXPERTS:
            raise ValueError(
                "MegaNv takes TRTLLM-Gen NVFP4 experts of shape "
                f"[{EXPERTS}, {2 * INTER}, {HIDDEN // 2}] / "
                f"[{EXPERTS}, {HIDDEN}, {INTER // 2}] on SM100, got "
                f"{tuple(w13.shape)} / {tuple(w2.shape)} ({w13.dtype})"
            )
        if not _layout_matches():
            raise ValueError("TRTLLM-Gen's NVFP4 weight row order changed")
        device = w13.device
        self.rows2 = _shuffled_rows(HIDDEN).view(-1, TILE)[0].to(device, torch.int32)
        self.w13, self.w2 = w13, w2
        self.sources = (w13_sf, w2_sf, bias, gate_scale, linear_scale, out_scale)
        self.addresses = (w13.data_ptr(), w2.data_ptr())
        self._derive()
        self.maps = torch.cat([_weight_map(w13), _weight_map(w2)])
        self.scale = float(scale)
        self.identity = torch.arange(
            self.MAX_TOKENS * TOP_K, dtype=torch.int32, device=device
        ).view(self.MAX_TOKENS, TOP_K)
        # Token tensor map templates per token count (base address replaced
        # per launch) and one live map per CTA of the many-token kernel.
        many = range(self.SMALL_TOKENS + 1, self.MAX_TOKENS + 1)
        self.token_maps = _token_maps(w13, many).view(-1, 128)
        self.map_slots = torch.zeros(
            self.MAX_CLUSTERS * CLUSTER * 128, dtype=torch.uint8, device=device
        )

    def _derived(self) -> dict[str, torch.Tensor]:
        w13_sf, w2_sf, bias, gate, linear, out = self.sources
        return {
            "w13_sf": w13_sf.view(torch.uint8).reshape(-1),
            "w2_sf": w2_sf.view(torch.uint8).reshape(-1),
            "bias": bias.float().contiguous(),
            "g1": gate.float().reshape(-1).contiguous(),
            "gc": linear.float().reshape(-1).contiguous(),
            "g2": out.float().reshape(-1).contiguous(),
        }

    def _derive(self) -> None:
        for name, value in self._derived().items():
            setattr(self, name, value)

    def process_weights_after_loading(self) -> None:
        """After a weight update: refill the scale copies in place. The weights
        must not have moved: the tensor maps address them."""
        if (self.w13.data_ptr(), self.w2.data_ptr()) != self.addresses:
            raise RuntimeError(
                "GLM Loop MegaNv: the routed expert weights moved; the tensor "
                "maps would read the old storage"
            )
        for name, value in self._derived().items():
            if getattr(self, name).data_ptr() != value.data_ptr():  # else a view
                refill_derived(self, name, value)

    def _key(self, tokens: int) -> tuple:
        if tokens > self.SMALL_TOKENS:
            return ("many", tokens, self.scale, self.MAX_CLUSTERS, self.MAX_STAGES)
        clusters = TOP_K * tokens if tokens <= 1 else self.MAX_CLUSTERS
        # The deepest weight ring the shared memory holds.
        stages = 2
        while stages < self.MAX_STAGES:
            if _MegaNvKernel(tokens, stages + 1, 1.0, clusters).smem + 1024 > SMEM:
                break
            stages += 1
        return (tokens, stages, self.scale, clusters)

    def warmup(self) -> None:
        """Compile every served token count (outside graph capture)."""
        device = self.w13.device
        for tokens in range(1, self.SERVE_TOKENS + 1):
            self(
                torch.zeros(tokens, HIDDEN // 2, dtype=torch.uint8, device=device),
                torch.zeros(tokens, HIDDEN // 16, dtype=torch.uint8, device=device),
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
            a1q: the tokens' packed E2M1 codes [T, H / 2], 1 <= T <= 32.
            a1q_s: their E4M3 scales [T, H / 16] (linear layout).
            logits: FP32 router logits [T, E].
            out: optional [T * 8, H] BF16 output for the rows.

        Returns:
            The unweighted BF16 rows [T * 8, H] in (token, k) order, the BF16
            weights [T, 8], the identity permutation [T, 8] and the expert ids
            [T, 8] (int32), as TRTLLM-Gen's unfinalized output.

        """
        t = a1q.shape[0]
        assert 1 <= t <= self.MAX_TOKENS and a1q.numel() == t * HIDDEN // 2
        assert a1q.is_contiguous() and a1q.data_ptr() % 16 == 0
        assert a1q_s.numel() == t * HIDDEN // 16 and a1q_s.is_contiguous()
        assert logits.dtype == torch.float32 and logits.shape == (t, EXPERTS)
        assert logits.is_contiguous()
        device = a1q.device
        if out is None:
            out = torch.empty(t * TOP_K, HIDDEN, dtype=torch.bfloat16, device=device)
        ids = torch.empty(t, TOP_K, dtype=torch.int32, device=device)
        weights = torch.empty(t, TOP_K, dtype=torch.bfloat16, device=device)
        x = a1q.view(torch.uint8).view(t, HIDDEN // 2)
        xs = a1q_s.view(torch.uint8).view(t, HIDDEN // 16)
        tail = (x, xs, logits, self.bias, self.rows2, self.g1, self.gc, self.g2, out,
                ids.view(-1), weights.view(-1))  # fmt: skip
        args: tuple
        if t > self.SMALL_TOKENS:
            template = self.token_maps[t - self.SMALL_TOKENS - 1]
            args = (self.maps, self.map_slots, template, self.w13_sf, self.w2_sf,
                    *tail)  # fmt: skip
        else:
            args = (self.maps, self.w13_sf, self.w2_sf, *tail)
        st = stream(device)
        key = self._key(t)
        if key not in _compiled:
            kernel: _MegaNvKernel | _MegaNvManyKernel
            if t > self.SMALL_TOKENS:
                kernel = _MegaNvManyKernel(t, self.scale, *key[3:])
            else:
                kernel = _MegaNvKernel(t, key[1], self.scale, key[3])
            _compiled[key] = cute.compile(kernel, *(to_cute(a, 16) for a in args), st)
        _compiled[key](*(to_cute(a, 16) for a in args), st)
        return out, weights, self.identity[:t], ids
