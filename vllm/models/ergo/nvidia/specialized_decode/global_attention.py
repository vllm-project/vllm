# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo FP8 global verify-decode attention (SM100/103 tcgen05 kind::f8f6f4).

128-token TMA ring with hi/lo FP8 split for Q and P (x ~ hi + lo / 16),
lazy online softmax rescaling, and single-kernel DSMEM + atomic cluster merge.
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import (
    BFloat16,
    Boolean,
    Float16,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint16,
    Uint32,
    const_expr,
)
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, vector
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapL2Promotion,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from vllm.cute_utils import _tcgen05 as tcgen05
from vllm.cute_utils.ptx_mem import ld_global_v4, st_global_v4
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (  # noqa: E501
    _asm,
    _ir,
    _ordered,
    _unpack,
    atomic_add1_acq_rel_u32_address,
    atomic_exch_zero_u32_address,
    bf16x2_to_f32x2,
    load_global_nc_s32_or,
    load_shared_f32_address,
    load_shared_f32x2_address,
    load_shared_f32x4_address,
    load_shared_u32x4_unpacked,
    map_shared_address_to_peer,
    pack_bf16x2_rn,
    store_global_f32_address,
    store_shared_f32_address,
    tma_load_2d,
)


@dsl_user_op
def pack_f16x2_rn(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    v = vector.from_elements(
        ir.VectorType.get([2], T.f16()),
        [Float16(lo).ir_value(loc=loc, ip=ip), Float16(hi).ir_value(loc=loc, ip=ip)],
        loc=loc,
        ip=ip,
    )
    return Uint32(llvm.bitcast(T.i32(), v, loc=loc, ip=ip))


@dsl_user_op
def f16x2_to_f32x2(word: Uint32, *, loc=None, ip=None) -> tuple:
    v = llvm.bitcast(
        ir.VectorType.get([2], T.f16()),
        Uint32(word).ir_value(loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    lo = Float16(
        vector.extract(v, dynamic_position=[], static_position=[0], loc=loc, ip=ip)
    )
    hi = Float16(
        vector.extract(v, dynamic_position=[], static_position=[1], loc=loc, ip=ip)
    )
    return Float32(lo), Float32(hi)


@dsl_user_op
def bulk_copy_to_peer(
    dst: Int32, src: Int32, size: Int32, mbar: Int32, *, loc=None, ip=None
) -> None:
    """Block-to-peer shared copy via TMA bulk."""
    _ordered(
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes"
        " [$0], [$1], $2, [$3];",
        "r,r,r,r",
        (Int32(dst), Int32(src), Int32(size), Int32(mbar)),
        loc,
        ip,
    )


# Design choices (the shapes come from the inputs, see ErgoGlobalAttnKernel).
TILE = 128  # tokens a tile: the MMA M
STAGES = 4  # K | V tiles in the TMA ring
SOFT = 16  # softmax warps: warp w owns lanes 32*(w%4)+[0,32), rows rh*(w//4)+[0,rh)
GROUPS = SOFT // 4  # row groups of 4 softmax warps (all 128 token lanes)
PBUF = 2  # P buffers: softmax(i) waits only for PV(i - PBUF)
MAX_TILES = 256  # tiles a CTA (its block-table slice in shared memory)
RESCALE = 8.0  # lazy rescale threshold in log2 units: P <= 256 < 448 (E4M3 max)
PRODUCER = SOFT  # TMA warp
MMA_WARP = SOFT + 1  # QK and PV issuer, owns the tensor memory
WARPS = SOFT + 2
THREADS = 32 * WARPS
# Named barriers: 0 the CTA, 1 .. GROUPS a row group of softmax warps, then
BAR_SOFT = 1 + GROUPS  # all softmax warps
BAR_TMEM = 2 + GROUPS  # tensor memory allocated: MMA warp arrives, softmax waits
NEG_BIG = -1e30
NEG_INF = float("-inf")
LOG2E = 1.4426950408889634
COUNTER_BYTES = 64  # workspace head: one u32 counter a head

# One FP8 head-dim row of K, V and Q is one 128-byte swizzle row: the shared
# memory layouts and descriptors below need head_dim == SW128_ROW.
SW128_ROW = 128
SW128 = 2


def _desc(lbo: int, sbo: int, swizzle: int) -> int:
    return ((lbo >> 4) << 16) | ((sbo >> 4) << 32) | (1 << 46) | (swizzle << 61)


DESC_KMAJ = _desc(16, 8 * SW128_ROW, SW128)  # K tile, Q: 8-row groups 1024 B apart
DESC_V = _desc(TILE * SW128_ROW // 2, 8 * SW128_ROW, SW128)  # V^T: dims contiguous
DESC_P = _desc(128, TILE * 16, 0)  # P^T: 8-token core matrices, 16-column chunks


# --- PTX wrappers ------------------------------------------------------------


@dsl_user_op
def umma(
    dtmem: Int32,
    adesc: Int64,
    bdesc: Int64,
    idesc: int,
    acc: Int32,
    *,
    loc=None,
    ip=None,
):
    _ordered(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $3, 0;\n\t"
        f"tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], $1, $2, {idesc}, p;\n\t}}",
        "r,l,l,r",
        (Int32(dtmem), Int64(adesc), Int64(bdesc), Int32(acc)),
        loc,
        ip,
    )


@dsl_user_op
def quant_hilo_f32(x0: Float32, x1: Float32, *, loc=None, ip=None) -> tuple:
    """(hi, lo) E4M3 pairs (low byte = x0) with lo = e4m3(16 (x - hi)), the
    residual taken exactly in FP32."""
    pair = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        _ir((Float32(x0), Float32(x1)), loc=loc, ip=ip),
        "{\n\t.reg .b16 h, l, a, b;\n\t.reg .b32 hf;\n\t.reg .f32 h0, h1, r0, r1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 h, $3, $2;\n\t"
        "cvt.rn.f16x2.e4m3x2 hf, h;\n\tmov.b32 {a, b}, hf;\n\t"
        "cvt.f32.f16 h0, a;\n\tcvt.f32.f16 h1, b;\n\t"
        "sub.f32 r0, $2, h0;\n\tsub.f32 r1, $3, h1;\n\t"
        "mul.f32 r0, r0, 0f41800000;\n\tmul.f32 r1, r1, 0f41800000;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 l, r1, r0;\n\t"
        "cvt.u32.u16 $0, h;\n\tcvt.u32.u16 $1, l;\n\t}",
        "=r,=r,f,f",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _unpack(pair, Uint32, 2, loc=loc, ip=ip)


@dsl_user_op
def p_ex2_hilo(s0, s1, l0, l1, k16: Uint32, *, loc=None, ip=None) -> tuple:
    """P = 2^s as one ex2.f16x2 (f16 error 2^-9.9, below the ~8 bits P keeps);
    returns (the (hi, lo) E4M3 pair word as f32 bits, l0 + p0, l1 + p1)."""
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 3),
        _ir(
            (Float32(s0), Float32(s1), Float32(l0), Float32(l1), Uint32(k16)),
            loc=loc,
            ip=ip,
        ),
        "{\n\t.reg .b16 h, l, e0, e1;\n\t.reg .b32 hf, pf, d;\n\t"
        "cvt.rn.f16x2.f32 pf, $4, $3;\n\t"
        "ex2.approx.f16x2 pf, pf;\n\t"
        "mov.b32 {e0, e1}, pf;\n\t"
        "add.rn.f32.f16 $1, e0, $5;\n\t"
        "add.rn.f32.f16 $2, e1, $6;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 h, pf;\n\t"
        "cvt.rn.f16x2.e4m3x2 hf, h;\n\t"
        "sub.rn.f16x2 d, pf, hf;\n\t"
        "mul.rn.f16x2 d, d, $7;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 l, d;\n\t"
        "mov.b32 $0, {h, l};\n\t}",
        "=f,=f,=f,f,f,f,f,r",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _unpack(out, Float32, 3, loc=loc, ip=ip)


def lse_merge(lses, words) -> tuple:
    """Merges normalized F16 partials (4 f16x2 words each) by their log2-sum-exp:
    returns (max lse, sum of weights, the 8 weighted sums)."""
    mx = Float32(NEG_BIG)
    for lse in lses:
        mx = cute.arch.fmax(mx, lse)
    acc = [Float32(0.0)] * 8
    sw = Float32(0.0)
    for lse, ws in zip(lses, words):
        w = cute.math.exp2(lse - mx, fastmath=True)
        sw = sw + w
        for k in range(4):
            x0, x1 = f16x2_to_f32x2(ws[k])
            acc[2 * k] = w * x0 + acc[2 * k]
            acc[2 * k + 1] = w * x1 + acc[2 * k + 1]
    return mx, sw, acc


# --- the kernel ----------------------------------------------------------------


class ErgoGlobalAttnKernel:
    """`qt` query tokens of one request, `heads` query heads on one KV head
    (also the cluster size: CTA h merges head h), `ncl` clusters."""

    def __init__(self, ncl: int, page: int, qt: int, heads: int, head_dim: int):
        assert page % TILE == 0 and head_dim == SW128_ROW
        self.ncl, self.page, self.qt, self.heads, self.d = (
            ncl,
            page,
            qt,
            heads,
            head_dim,
        )
        self.rows = qt * heads  # query rows, row r = token * heads + head
        self.ncol = 2 * self.rows  # MMA N: (hi, lo) per row
        self.rh = self.rows // GROUPS  # rows a softmax warp
        assert self.rows % GROUPS == 0 and self.rh % 2 == 0 and self.ncol <= 256
        self.slot_bytes, self.lse = slot_bytes(head_dim), 2 * head_dim
        assert 4 * heads <= COUNTER_BYTES
        # Shared memory, 1024-aligned base: the K | V ring (later the merge
        # staging), Q hi/lo, P^T buffers, then the merge inbox and scratch.
        self.stage_bytes = 2 * TILE * head_dim  # K | V
        self.p_bytes = (self.ncol // 16) * TILE * 16  # [ncol / 16][TILE][16 B]
        self.s_q = STAGES * self.stage_bytes  # [ncol][128 B] SW128 K-major
        self.s_p = self.s_q + self.ncol * head_dim
        self.s_recv = self.s_p + PBUF * self.p_bytes  # [heads][qt] slots
        self.s_amax = self.s_recv + heads * qt * self.slot_bytes  # [SOFT] f32
        self.s_vote = self.s_amax + 4 * SOFT  # [2 parity][GROUPS][4 warps] u32
        self.s_rmax = self.s_vote + 2 * GROUPS * 16  # [GROUPS][rh][4 warps] f32
        self.s_lsum = self.s_rmax + GROUPS * 4 * self.rh * 4  # [rows] f32
        self.smem_bytes = self.s_lsum + 4 * self.rows
        # Row sums go through the ring past the staged partials, 1024-aligned.
        self.s_lscratch = -(-heads * qt * self.slot_bytes // 1024) * 1024
        assert self.s_q % 1024 == 0 and self.s_p % 1024 == 0
        assert (
            self.s_lscratch + GROUPS * self.rh * TILE * 4 <= STAGES * self.stage_bytes
        )
        # Tensor memory columns: S double buffer, then O.
        self.t_o = 2 * self.ncol
        # E4M3 x E4M3 -> F32, N = ncol, M = TILE; PV: A, B MN-major.
        self.idesc_qk = (1 << 4) | ((self.ncol >> 3) << 17) | ((TILE >> 4) << 24)
        self.idesc_pv = self.idesc_qk | (1 << 15) | (1 << 16)

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        kv: cute.Tensor,
        bt: cute.Tensor,
        seq_lens: cute.Tensor,
        out: cute.Tensor,
        workspace: cute.Tensor,
        scale_log2: Float32,
        v_scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        # The cache as [pages * page][2 * head_dim] bytes: a box is one tile's
        # K (or V) half.
        tm = create_tensor_map_tiled(
            kv.iterator.toint(),
            Uint8,
            [2 * self.d, kv.shape[0] * self.page],
            [2 * self.d // 16],
            [self.d, TILE],
            swizzle=TensorMapSwizzle.s128b,
            l2_promotion=TensorMapL2Promotion.l2_256b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        self.kernel(
            tm,
            q.iterator.toint(),
            bt.iterator.toint(),
            seq_lens.iterator.toint(),
            out.iterator.toint(),
            workspace.iterator.toint(),
            scale_log2,
            v_scale,
        ).launch(
            grid=(self.heads * self.ncl, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(self.heads, 1, 1),
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        tm: cutlass.GridConstant[TensorMap],
        q: Int64,
        bt: Int64,
        seq_len_ptr: Int64,
        out: Int64,
        workspace: Int64,
        scale_log2: Float32,
        v_scale: Float32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tid >> 5
        lane = tid & 31
        rank = cute.arch.block_idx_in_cluster()
        cl = bidx // self.heads
        alloc = cutlass.memory.SmemAllocator()
        data_ptr = alloc.allocate(self.smem_bytes, byte_alignment=1024)
        s_bt = alloc.allocate_tensor(
            Uint32, cute.make_layout(MAX_TILES), byte_alignment=4
        )
        s_taddr = alloc.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=8)
        s_last = alloc.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=4)
        b_full = alloc.allocate_array(Int64, STAGES, byte_alignment=8)
        b_empty = alloc.allocate_array(Int64, STAGES, byte_alignment=8)
        b_sfull = alloc.allocate_array(Int64, 2, byte_alignment=8)
        b_sempty = alloc.allocate_array(Int64, 2, byte_alignment=8)
        b_pfull = alloc.allocate_array(Int64, PBUF, byte_alignment=8)
        b_pempty = alloc.allocate_array(Int64, PBUF, byte_alignment=8)
        b_qfull = alloc.allocate_array(Int64, 1, byte_alignment=8)
        b_odone = alloc.allocate_array(Int64, 1, byte_alignment=8)
        b_recv = alloc.allocate_array(Int64, 1, byte_alignment=8)

        smem = Int32(data_ptr.toint())
        ring = smem
        recv_bar = Int32(b_recv.toint())
        tm_ptr = tm.get_ptr().toint()

        if warp == Int32(PRODUCER):
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(STAGES):
                    cute.arch.mbarrier_init(b_full + s, 1)
                    cute.arch.mbarrier_init(b_empty + s, 1)
                for b in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(b_sfull + b, 1)
                    cute.arch.mbarrier_init(b_sempty + b, SOFT * 32)
                for b in cutlass.range_constexpr(PBUF):
                    cute.arch.mbarrier_init(b_pfull + b, SOFT * 32)
                    cute.arch.mbarrier_init(b_pempty + b, 1)
                cute.arch.mbarrier_init(b_qfull, SOFT * 32)
                cute.arch.mbarrier_init(b_odone, 1)
                cute.arch.mbarrier_init(b_recv, 1)
                cute.arch.mbarrier_init_fence()
                # Armed now: the 8 peers' partials complete it in the merge tail.
                cute.arch.mbarrier_arrive_and_expect_tx(
                    b_recv, self.heads * self.qt * self.slot_bytes
                )
        cute.arch.barrier()
        # Pairs with the cluster_wait before the merge tail's copies: a peer
        # copies into this CTA only once its b_recv is initialized and armed.
        cute.arch.cluster_arrive_relaxed()

        seq_len = load_global_nc_s32_or(seq_len_ptr, Int32(1), Int32(0))
        ntiles = (seq_len + TILE - 1) // TILE
        nctas = Int32(self.heads * self.ncl)
        t_begin = (bidx * ntiles) // nctas
        t_end = ((bidx + 1) * ntiles) // nctas
        count = t_end - t_begin
        new_from = seq_len - self.qt

        if warp == Int32(PRODUCER):
            # Ring row of each of this CTA's tiles, from the block table.
            tiles_per_page = self.page // TILE
            for base in range(0, count, 32):
                idx = base + lane
                if idx < count:
                    tile = t_begin + idx
                    entry = load_global_nc_s32_or(
                        bt + Int64(tile // tiles_per_page) * 4, Int32(1), Int32(0)
                    )
                    s_bt[idx] = Uint32(
                        entry * self.page + (tile % tiles_per_page) * TILE
                    )
            cute.arch.sync_warp()
            for i in range(count):
                s = i % STAGES
                if i >= STAGES:
                    cute.arch.mbarrier_wait(b_empty + s, ((i // STAGES) - 1) & 1)
                tile = t_begin + i
                # Tiles before the qt new tokens hold KV no running kernel
                # writes: load them before the PDL wait, the rest after it.
                if (tile + 1) * TILE > new_from:
                    cute.arch.griddepcontrol_wait()
                row = Int32(s_bt[i])
                bar = b_full + s
                bar_addr = Int32(bar.toint())
                dst = ring + s * self.stage_bytes
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar, self.stage_bytes)
                    tma_load_2d(dst, tm_ptr, Int32(0), row, bar_addr)
                    tma_load_2d(
                        dst + TILE * self.d, tm_ptr, Int32(self.d), row, bar_addr
                    )
        elif warp == Int32(MMA_WARP):
            # S(i) = K(i) Q^T into the S double buffer, O += V(i)^T P(i)^T.
            # Order: QK(0), QK(1), then per tile PV(i), QK(i + 2). Softmax frees
            # S(i) before it publishes P(i), so QK(i + 2) never waits behind PV.
            # Tensor memory is allocated after the PDL wait: a CTA launched
            # early must not hold columns an earlier kernel may still need.
            cute.arch.griddepcontrol_wait()
            tcgen05.alloc(s_taddr.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
            tcgen05.fence_before_thread_sync()
            cute.arch.barrier_arrive(
                barrier_id=BAR_TMEM, number_of_threads=32 * (SOFT + 1)
            )
            tbase = s_taddr[0]
            q_desc = Int64(DESC_KMAJ) | Int64(((smem + self.s_q) >> 4) & 0x3FFF)
            cute.arch.mbarrier_wait(b_qfull, 0)
            tcgen05.fence_after_thread_sync()
            for i in range(cutlass.min(count, 2)):
                self.issue_qk(ring, tbase, q_desc, i, b_full, b_sfull)
            for i in range(count):
                s = i % STAGES
                b = i % PBUF
                cute.arch.mbarrier_wait(b_pfull + b, (i // PBUF) & 1)
                tcgen05.fence_after_thread_sync()
                v_desc = Int64(DESC_V) | Int64(
                    ((ring + s * self.stage_bytes + TILE * self.d) >> 4) & 0x3FFF
                )
                p_desc = Int64(DESC_P) | Int64(
                    ((smem + self.s_p + b * self.p_bytes) >> 4) & 0x3FFF
                )
                with cute.arch.elect_one():
                    for k in cutlass.range_constexpr(4):
                        acc = Int32(1) if const_expr(k > 0) else Int32(i > 0)
                        umma(
                            tbase + self.t_o,
                            v_desc + 256 * k,
                            p_desc + 32 * k,
                            self.idesc_pv,
                            acc,
                        )
                tcgen05.commit(b_empty + s)
                tcgen05.commit(b_pempty + b)
                if i + 2 < count:
                    # S buffer i % 2 is free once softmax(i) has read S(i).
                    cute.arch.mbarrier_wait(b_sempty + i % 2, (i // 2) & 1)
                    self.issue_qk(ring, tbase, q_desc, i + 2, b_full, b_sfull)
            tcgen05.commit(b_odone)
        else:
            # Softmax warps: q is written by the front, so after the PDL wait.
            cute.arch.griddepcontrol_wait()
            c = self.prep_q(smem, q, tid, warp, lane, scale_log2)
            cute.arch.fence_view_async_shared()
            cute.arch.mbarrier_arrive(b_qfull)
            cute.arch.barrier(barrier_id=BAR_TMEM, number_of_threads=32 * (SOFT + 1))
            tcgen05.fence_after_thread_sync()
            self.softmax(
                smem,
                s_taddr[0],
                warp,
                lane,
                count,
                t_begin,
                new_from,
                c,
                (b_sfull, b_sempty, b_pfull, b_pempty, b_odone),
            )

        # Dependents (wo) launch now: their prologue overlaps the merge tail.
        # Triggering after the output was written measured slower.
        cute.arch.griddepcontrol_launch_dependents()
        # The softmax warps' partials (staged in the ring) are complete, and
        # the last tensor memory read is done before the dealloc.
        cute.arch.fence_view_async_shared()
        tcgen05.fence_before_thread_sync()
        cute.arch.barrier()
        if warp == Int32(MMA_WARP):
            tcgen05.fence_after_thread_sync()
            tcgen05.dealloc()

        # --- merge tail ---
        # Each CTA's partial for head h goes to CTA h of the cluster, which
        # merges the 8 into the workspace; the last cluster to finish a head
        # merges the ncl cluster partials into the output.
        stage_a = ring  # softmax staged this CTA's partial by head here
        cute.arch.cluster_wait()  # every peer's b_recv is armed (setup arrive)
        if warp == Int32(0):
            with cute.arch.elect_one():
                for h in cutlass.range_constexpr(self.heads):
                    bulk_copy_to_peer(
                        map_shared_address_to_peer(
                            smem + self.s_recv + rank * (self.qt * self.slot_bytes),
                            Int32(h),
                        ),
                        stage_a + h * (self.qt * self.slot_bytes),
                        Int32(self.qt * self.slot_bytes),
                        map_shared_address_to_peer(recv_bar, Int32(h)),
                    )
        cute.arch.mbarrier_wait(b_recv, 0)  # all 8 partials of head `rank` in
        # Our partials reached every peer, so our outgoing copies are done
        # reading stage_a: pairs with the final cluster_wait before exit.
        cute.arch.cluster_arrive_relaxed()
        part = (
            workspace
            + COUNTER_BYTES
            + (Int64(rank) * self.ncl + Int64(cl)) * (self.qt * self.slot_bytes)
        )
        chunks = self.d // 8  # 8 dims (one 16-byte F16 word group) an item
        for item in cutlass.range(tid, self.qt * chunks, THREADS, unroll=1):
            qt = item // chunks
            d8 = item % chunks
            rows = [
                smem + self.s_recv + (src * self.qt + qt) * self.slot_bytes
                for src in range(self.heads)
            ]
            mx, sw, acc = lse_merge(
                [load_shared_f32_address(row + self.lse) for row in rows],
                [load_shared_u32x4_unpacked(row + 16 * d8) for row in rows],
            )
            inv = cutlass.select_(
                sw > Float32(0.0), cute.arch.rcp_approx(sw), Float32(0.0)
            )
            packed = [
                pack_f16x2_rn(acc[2 * k] * inv, acc[2 * k + 1] * inv) for k in range(4)
            ]
            dst = part + Int64(qt * self.slot_bytes)
            st_global_v4(dst + Int64(16 * d8), *packed)
            store_global_f32_address(
                dst + self.lse,
                mx + cute.math.log2(sw, fastmath=True),
                Int32(d8 == Int32(0)),
            )
        # Count this cluster's head-`rank` partial in; the cluster that
        # arrives last merges all ncl of them (acq_rel: it sees their stores)
        # and resets the counter for the next call.
        cute.arch.barrier()
        counter = workspace + Int64(4 * rank)
        if tid == Int32(0):
            arrived = atomic_add1_acq_rel_u32_address(counter)
            s_last[0] = Int32(arrived == Uint32(self.ncl - 1))
        cute.arch.barrier()
        if s_last[0] != Int32(0):
            head_parts = (
                workspace
                + COUNTER_BYTES
                + Int64(rank) * self.ncl * (self.qt * self.slot_bytes)
            )
            for item in cutlass.range(tid, self.qt * chunks, THREADS, unroll=1):
                qt = item // chunks
                d8 = item % chunks
                rows = [
                    head_parts + Int64(z * self.qt + qt) * self.slot_bytes
                    for z in range(self.ncl)
                ]
                # .cg: written by other CTAs during this kernel.
                lses = [
                    Float32(
                        cute.arch.load(
                            cute.make_ptr(
                                Float32, row + self.lse, cute.AddressSpace.gmem
                            ),
                            Float32,
                            cop="cg",
                        )
                    )
                    for row in rows
                ]
                words = []
                for row in rows:
                    v = cute.arch.load(
                        cute.make_ptr(
                            Uint32,
                            row + Int64(16 * d8),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        ir.VectorType.get([4], T.i32()),
                        cop="cg",
                    )
                    words.append(
                        [
                            Uint32(
                                vector.extract(
                                    v, dynamic_position=[], static_position=[k]
                                )
                            )
                            for k in range(4)
                        ]
                    )
                _, sw, acc = lse_merge(lses, words)
                inv = cute.arch.rcp_approx(sw) * v_scale
                dst = (
                    out
                    + (
                        Int64(qt) * (self.heads * self.d)
                        + Int64(rank * self.d + 8 * d8)
                    )
                    * 2
                )
                packed = [
                    pack_bf16x2_rn(acc[2 * k] * inv, acc[2 * k + 1] * inv)
                    for k in range(4)
                ]
                st_global_v4(dst, *packed)
            if tid == Int32(0):
                atomic_exch_zero_u32_address(counter)
        cute.arch.cluster_wait()  # no CTA exits while a peer's copy reads it

    @cute.jit
    def issue_qk(self, ring, tbase, q_desc, i, b_full, b_sfull) -> None:
        s = i % STAGES
        b = i % 2
        cute.arch.mbarrier_wait(b_full + s, (i // STAGES) & 1)
        tcgen05.fence_after_thread_sync()
        k_desc = Int64(DESC_KMAJ) | Int64(((ring + s * self.stage_bytes) >> 4) & 0x3FFF)
        with cute.arch.elect_one():
            for k in cutlass.range_constexpr(4):
                umma(
                    tbase + b * self.ncol,
                    k_desc + 2 * k,
                    q_desc + 2 * k,
                    self.idesc_qk,
                    Int32(k > 0),
                )
        tcgen05.commit(b_sfull + b)

    # --- softmax warps ----------------------------------------------------------

    @cute.jit
    def prep_q(self, smem, q, tid, warp, lane, scale_log2) -> Float32:
        """Q rows (hi, lo) into `[ncol][128 B]` (SW128 K-major, column order
        above), all scaled by one power of two sigma (max |x sigma| in
        [128, 256)): every BF16 value within 13 binades of the max is exact as
        hi + lo / 16. Returns the score factor c = scale_log2 / sigma (the
        same in every thread)."""
        item = tid  # (row, 32-dim quarter): 4 * rows of the softmax threads
        r = item // 4
        if item >= Int32(4 * self.rows):
            r = Int32(0)
        qc = item % 4
        src = q + Int64(r * self.d + 32 * qc) * 2  # row r = token * heads + h
        words = []
        for j in cutlass.range_constexpr(4):
            words.extend(ld_global_v4(src + 16 * j))
        xs = []
        for w in words:
            x0, x1 = bf16x2_to_f32x2(w)
            xs += [x0, x1]
        amax = Float32(0.0)
        for k in cutlass.range_constexpr(32):
            amax = cute.arch.fmax(amax, cute.math.absf(xs[k]))
        if item >= Int32(4 * self.rows):
            amax = Float32(0.0)
        amax = Float32(cute.arch.warp_redux_sync(amax, "fmax"))
        if lane == Int32(0):
            store_shared_f32_address(smem + self.s_amax + 4 * warp, amax, Int32(1))
        cute.arch.barrier(barrier_id=Int32(BAR_SOFT), number_of_threads=32 * SOFT)
        am = []
        for k in cutlass.range_constexpr(SOFT // 4):
            am.extend(load_shared_f32x4_address(smem + self.s_amax + 16 * k))
        gm = Float32(0.0)
        for k in cutlass.range_constexpr(SOFT // 2):
            gm = cute.arch.fmax(cute.arch.fmax(gm, am[2 * k]), am[2 * k + 1])
        e = (Float32(gm).bitcast(Int32) >> 23) & 0xFF  # biased exponent of the max
        sig_e = Int32(127 + 127 + 7) - e
        if sig_e > Int32(254):
            sig_e = Int32(254)
        sigma = Int32(sig_e << 23).bitcast(Float32)
        if item < Int32(4 * self.rows):
            his = []
            los = []
            for k in cutlass.range_constexpr(16):
                h, l_ = quant_hilo_f32(xs[2 * k] * sigma, xs[2 * k + 1] * sigma)
                his.append(h)
                los.append(l_)
            hw = [
                Uint32(cute.arch.prmt(his[2 * k], his[2 * k + 1], 0x5410))
                for k in range(8)
            ]
            lw = [
                Uint32(cute.arch.prmt(los[2 * k], los[2 * k + 1], 0x5410))
                for k in range(8)
            ]
            for part, ws in ((0, hw), (2, lw)):
                n = 4 * (r // 2) + (r % 2) + part
                rowbase = (
                    smem + self.s_q + (n // 8) * (8 * SW128_ROW) + (n % 8) * SW128_ROW
                )
                for jj in cutlass.range_constexpr(2):
                    chunk = 2 * qc + jj
                    dst_q = cute.make_tensor(
                        cute.make_ptr(
                            Uint32,
                            rowbase + ((chunk ^ (n % 8)) * 16),
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        cute.make_layout(4),
                    )
                    for e in cutlass.range_constexpr(4):
                        dst_q[e] = ws[4 * jj + e]
        return scale_log2 * cute.arch.rcp_approx(sigma)

    def ld_rows(self, row, col) -> list:
        v = []
        for k in range(2 * self.rh // 8):
            r = tcgen05.ld(row, col + 8 * k, "32x32b", 8)
            v.extend(r[e] for e in range(8))
        if (2 * self.rh) % 8:
            r = tcgen05.ld(row, col + 8 * (2 * self.rh // 8), "32x32b", 4)
            v.extend(r[e] for e in range(4))
        return v

    @cute.jit
    def softmax(
        self, smem, tbase, warp, lane, count, t_begin, new_from, c, bars
    ) -> None:
        b_sfull, b_sempty, b_pfull, b_pempty, b_odone = bars
        qw = warp % 4
        rg = warp // 4
        t = 32 * qw + lane
        trow = 32 * qw
        negm = cute.make_rmem_tensor(cute.make_layout((self.rh,)), Float32)
        lsum = cute.make_rmem_tensor(cute.make_layout((self.rh,)), Float32)
        s = cute.make_rmem_tensor(cute.make_layout((self.rh,)), Float32)
        for j in cutlass.range_constexpr(self.rh):
            negm[j] = Float32(0.0)
            lsum[j] = Float32(0.0)
        c16 = c * Float32(1.0 / 16)
        k16 = Uint32(0x4C004C00)  # 16.0 in F16 x2
        vote_at = smem + self.s_vote + rg * 16
        p_off = []  # P^T byte offset of each row pair (column bytes 4 pair .. + 3)
        for jp in cutlass.range_constexpr(self.rh // 2):
            n0 = 2 * self.rh * rg + 4 * jp
            p_off.append(t * 16 + (n0 // 16) * (TILE * 16) + (n0 % 16))
        for i in range(count):
            b = i % 2
            cute.arch.mbarrier_wait(b_sfull + b, (i // 2) & 1)
            tcgen05.fence_after_thread_sync()
            v = self.ld_rows(trow, tbase + b * self.ncol + 2 * self.rh * rg)
            tcgen05.wait_ld()
            tcgen05.fence_before_thread_sync()
            cute.arch.mbarrier_arrive(b_sempty + b)
            for jp in cutlass.range_constexpr(self.rh // 2):
                j = 2 * jp
                a0, a1 = cute.arch.fma_packed_f32x2(
                    (v[4 * jp], v[4 * jp + 1]),
                    (c, c),
                    (negm[j], negm[j + 1]),
                )
                x0, x1 = cute.arch.fma_packed_f32x2(
                    (v[4 * jp + 2], v[4 * jp + 3]), (c16, c16), (a0, a1)
                )
                s[j] = x0
                s[j + 1] = x1
            key = (t_begin + i) * TILE + t
            if (t_begin + i + 1) * TILE > new_from:
                for j in cutlass.range_constexpr(self.rh):
                    s[j] = cutlass.select_(
                        key <= new_from + (self.rh * rg + j) // 8,
                        s[j],
                        Float32(NEG_INF),
                    )
            worst = Float32(NEG_INF)
            for jp in cutlass.range_constexpr(self.rh // 2):
                worst = cute.arch.fmax(cute.arch.fmax(worst, s[2 * jp]), s[2 * jp + 1])
            # Lazy rescale: s is relative to the running max m, so P <= 2^s.
            # Keep m while every row's new scores stay within 2^RESCALE (P
            # still fits E4M3); otherwise all 4 warps of the row group move m
            # together (vote through smem, parity-double-buffered by tile).
            need = Int32(worst > Float32(RESCALE))
            if i == 0:
                need = Int32(1)
            vote = Int32(cute.arch.vote_any_sync(Boolean(need != Int32(0))))
            if lane == Int32(0):
                cute.arch.store(
                    cute.make_ptr(
                        Uint32,
                        vote_at + (i % 2) * (GROUPS * 16) + 4 * qw,
                        cute.AddressSpace.smem,
                    ),
                    Uint32(vote),
                )
            cute.arch.barrier(barrier_id=1 + rg, number_of_threads=128)
            votes = load_shared_u32x4_unpacked(vote_at + (i % 2) * (GROUPS * 16))
            if (votes[0] | votes[1] | votes[2] | votes[3]) != Uint32(0):
                self.rescale(
                    smem, trow, tbase, rg, qw, lane, i, negm, lsum, s, b_pempty
                )
            # P^T for this tile, once PV(i - 2) freed the buffer.
            pb = i % PBUF
            if i >= PBUF:
                cute.arch.mbarrier_wait(b_pempty + pb, ((i - PBUF) // PBUF) & 1)
            pbase = smem + self.s_p + pb * self.p_bytes
            for jp in cutlass.range_constexpr(self.rh // 2):
                j = 2 * jp
                w, l0, l1 = p_ex2_hilo(s[j], s[j + 1], lsum[j], lsum[j + 1], k16)
                word = Float32(w).bitcast(Uint32)
                lsum[j] = l0
                lsum[j + 1] = l1
                cute.arch.store(
                    cute.make_ptr(Uint32, pbase + p_off[jp], cute.AddressSpace.smem),
                    word,
                )
            # Zero V rows past seq_len (unwritten slots of the last page) so PV
            # never computes 0 * NaN: thread t owns key row t, row group rg
            # its quarter of the row.
            if key >= new_from + self.qt:
                quarter = self.d // GROUPS
                v_row = (
                    smem
                    + (i % STAGES) * self.stage_bytes
                    + TILE * self.d
                    + t * self.d
                    + rg * quarter
                )
                for k in cutlass.range_constexpr(quarter // 4):
                    cute.arch.store(
                        cute.make_ptr(Uint32, v_row + 4 * k, cute.AddressSpace.smem),
                        Uint32(0),
                    )
            cute.arch.fence_view_async_shared()
            tcgen05.fence_before_thread_sync()
            cute.arch.mbarrier_arrive(b_pfull + pb)
        # l per row over the 128 tokens (transposed through the free ring),
        # then O / l (F16) and lse into stage_a.
        cute.arch.mbarrier_wait(b_odone, 0)
        tcgen05.fence_after_thread_sync()
        lt = smem + self.s_lscratch + rg * (self.rh * TILE * 4)
        for j in cutlass.range_constexpr(self.rh):
            store_shared_f32_address(lt + (j * TILE + t) * 4, lsum[j], Int32(1))
        cute.arch.barrier(barrier_id=1 + rg, number_of_threads=128)
        # Row sums: 4 threads a row (32 tokens each, 8 LDS.128), two shuffle
        # levels; 1 / l and log2 l once per row (s_lsum, s_rmax). Shuffles
        # and LDS share the MIO pipe, so fewer shuffles is the point.
        item = 32 * qw + lane
        jr = item // 4
        x = Float32(0.0)
        if item < Int32(4 * self.rh):
            row = lt + (jr * TILE + 32 * (item % 4)) * 4
            rot = lane % 8  # lanes of one LDS phase on distinct banks
            v = []
            for k in cutlass.range_constexpr(8):
                v.extend(load_shared_f32x4_address(row + 16 * ((k + rot) % 8)))
            for _ in cutlass.range_constexpr(5):
                v = [v[2 * k] + v[2 * k + 1] for k in range(len(v) // 2)]
            x = v[0]
        x = x + cute.arch.shuffle_sync_bfly(x, offset=1)
        x = x + cute.arch.shuffle_sync_bfly(x, offset=2)
        ok = Int32((item % 4 == Int32(0)) & (item < Int32(4 * self.rh)))
        inv = cutlass.select_(x > Float32(0.0), cute.arch.rcp_approx(x), Float32(0.0))
        store_shared_f32_address(smem + self.s_lsum + 4 * (self.rh * rg + jr), inv, ok)
        # log2 l into this group's own (now idle) row-max scratch
        store_shared_f32_address(
            smem + self.s_rmax + 4 * (4 * self.rh * rg + jr),
            cute.math.log2(x, fastmath=True),
            ok,
        )
        cute.arch.barrier(barrier_id=1 + rg, number_of_threads=128)
        invs = []
        for k in cutlass.range_constexpr(self.rh // 2):
            invs.extend(
                load_shared_f32x2_address(
                    smem + self.s_lsum + 4 * (self.rh * rg + 2 * k)
                )
            )
        o = self.ld_rows(trow, tbase + self.t_o + 2 * self.rh * rg)
        tcgen05.wait_ld()
        stage_a = smem
        for j in cutlass.range_constexpr(self.rh):
            r = self.rh * rg + j
            hi_at = 4 * (j // 2) + (j % 2)
            val = (o[hi_at + 2] * Float32(1.0 / 16) + o[hi_at]) * invs[j]
            val = cutlass.select_(count > 0, val, Float32(0.0))  # no tile: O unset
            slot = stage_a + ((r % 8) * self.qt + r // 8) * self.slot_bytes
            cute.arch.store(
                cute.make_ptr(Uint16, slot + 2 * t, cute.AddressSpace.smem),
                Float16(val).bitcast(Uint16),
            )
        if t == Int32(0):
            for j in cutlass.range_constexpr(self.rh):
                r = self.rh * rg + j
                slot = stage_a + ((r % 8) * self.qt + r // 8) * self.slot_bytes
                lg2l = load_shared_f32_address(
                    smem + self.s_rmax + 4 * (4 * self.rh * rg + j)
                )
                store_shared_f32_address(slot + self.lse, lg2l - negm[j], Int32(1))

    @cute.jit
    def rescale(
        self, smem, trow, tbase, rg, qw, lane, i, negm, lsum, s, b_pempty
    ) -> None:
        """Exact tile max per row over the 128 tokens; move m (from scratch on
        the first tile), rescale l and (after PV(i - 1)) this group's O."""
        rmax = smem + self.s_rmax + 4 * (rg * 4 * self.rh)
        for j in cutlass.range_constexpr(self.rh):
            mx = Float32(cute.arch.warp_redux_sync(s[j] - negm[j], "fmax"))
            store_shared_f32_address(rmax + 4 * (4 * j + qw), mx, Int32(lane == 0))
        cute.arch.barrier(barrier_id=1 + rg, number_of_threads=128)
        first = i == 0
        corr = []
        for j in cutlass.range_constexpr(self.rh):
            parts = load_shared_f32x4_address(rmax + 16 * j)
            tmax = cute.arch.fmax(
                cute.arch.fmax(parts[0], parts[1]), cute.arch.fmax(parts[2], parts[3])
            )
            m_cur = -negm[j]
            floor = m_cur
            if first:
                floor = Float32(NEG_BIG)
            m_new = cute.arch.fmax(tmax, floor)
            delta = m_cur - m_new
            s[j] = s[j] + delta
            c = cute.math.exp2(delta, fastmath=True)
            if first:
                # l is still 0; a row with no visible key in this tile has
                # m_new = NEG_BIG, where 0 * ex2(1e30) would be NaN.
                c = Float32(0.0)
            lsum[j] = lsum[j] * c
            negm[j] = -m_new
            corr.append(c)
        if i > 0:
            cute.arch.mbarrier_wait(b_pempty + ((i - 1) % PBUF), ((i - 1) // PBUF) & 1)
            tcgen05.fence_after_thread_sync()
            ocol = tbase + self.t_o + 2 * self.rh * rg
            o = self.ld_rows(trow, ocol)
            tcgen05.wait_ld()
            row_of = [2 * (q // 4) + q % 2 for q in range(2 * self.rh)]
            buf8 = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
            for k in cutlass.range_constexpr(2 * self.rh // 8):
                for e in cutlass.range_constexpr(8):
                    buf8[e] = o[8 * k + e] * corr[row_of[8 * k + e]]
                tcgen05.st(trow, ocol + 8 * k, "32x32b", 8, buf8)
            if const_expr((2 * self.rh) % 8):
                k = 2 * self.rh // 8
                buf4 = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                for e in cutlass.range_constexpr(4):
                    buf4[e] = o[8 * k + e] * corr[row_of[8 * k + e]]
                tcgen05.st(trow, ocol + 8 * k, "32x32b", 4, buf4)
            tcgen05.wait_st()


@cache
def compile_global_attn(ncl: int, page: int, qt: int, heads: int, head_dim: int):
    width = heads * head_dim
    rows = make_fake_tensor(BFloat16, (qt, width), (width, 1), assumed_align=16)
    row_bytes = 2 * head_dim
    kv = make_fake_tensor(
        Uint8,
        (cute.sym_int32(), 1, page, row_bytes),
        (page * row_bytes, page * row_bytes, row_bytes, 1),
        assumed_align=16,
    )
    return cute.compile(
        ErgoGlobalAttnKernel(ncl, page, qt, heads, head_dim),
        rows,
        kv,
        make_fake_tensor(
            Int32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)
        ),
        make_fake_tensor(Int32, (cute.sym_int32(),), (cute.sym_int64(),)),
        rows,
        make_fake_tensor(Uint8, (cute.sym_int32(),), (1,), assumed_align=16),
        Float32(1.0),
        Float32(1.0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        # ptxas 13.3/13.4 segfault on this kernel at -O3 (the default).
        options="--enable-tvm-ffi --ptxas-options=-O2",
    )


def slot_bytes(head_dim: int) -> int:
    """A merge slot: one row's normalized F16 partial, then its log2-sum-exp."""
    return 2 * head_dim + 16


def workspace_bytes(ncl: int, query_rows: int, heads: int, head_dim: int) -> int:
    """A counter a head, then `[heads][ncl][query_rows]` merge slots."""
    return COUNTER_BYTES + heads * ncl * query_rows * slot_bytes(head_dim)


def default_ncl(num_sms: int, heads: int) -> int:
    """Clusters of `heads` CTAs (~210 KB shared memory each) that run at once."""
    return min(15, max(1, num_sms // heads - 1))


def max_supported_seq_len(ncl: int, heads: int) -> int:
    return MAX_TILES * TILE * heads * ncl


def unsupported(kv_cache: torch.Tensor, query_rows: int, heads: int) -> str | None:
    # Validated shape: 9 query tokens over 8 heads (other counts may fit the
    # layout but are untested).
    if query_rows != 9 or heads != 8:
        return f"query_rows={query_rows}, heads={heads} (supported: 9, 8)"
    if kv_cache.dim() != 4 or kv_cache.dtype not in (torch.float8_e4m3fn, torch.uint8):
        return f"kv_cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    _, hkv, page, row = kv_cache.shape
    stride = kv_cache.stride()
    if not (
        hkv == 1
        and row == 2 * SW128_ROW
        and page >= TILE
        and page % TILE == 0
        and stride == (page * row, page * row, row, 1)
        and kv_cache.data_ptr() % 16 == 0
    ):
        return f"kv_cache layout {tuple(kv_cache.shape)} {stride}"
    return None


def prepare(ncl: int, page: int, query_rows: int, heads: int, head_dim: int) -> None:
    compile_global_attn(ncl, page, query_rows, heads, head_dim)


def ergo_global_attn(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    scale: float,
    k_scale: float,
    v_scale: float,
    ncl: int,
) -> torch.Tensor:
    """One request of q.shape[0] tokens: q and out [tokens, heads * head_dim]
    with contiguous rows, kv_cache [pages, 1, page, 2 * head_dim] FP8 (or its
    uint8 view), block_table [reqs, pages] (row 0 is read), seq_lens [reqs];
    `workspace` (workspace_bytes) is zeroed once and kept, its counters
    reset themselves."""
    head_dim = kv_cache.shape[3] // 2
    qt, heads = q.shape[0], q.shape[1] // head_dim
    assert workspace.numel() >= workspace_bytes(ncl, qt, heads, head_dim)
    compile_global_attn(ncl, kv_cache.shape[2], qt, heads, head_dim)(
        q,
        kv_cache.view(torch.uint8),
        block_table,
        seq_lens,
        out,
        workspace,
        scale * k_scale * LOG2E,
        v_scale,
    )
    return out
