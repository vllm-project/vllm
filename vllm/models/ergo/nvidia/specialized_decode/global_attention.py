# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo BF16-Q FP8-KV global verify-decode attention (SM100/103 tcgen05 kind::f16).

One request verifying q_tokens <= 10 tokens, 8 query heads sharing one KV head of 128,
paged FP8 E4M3 K|V. Query rows (token * 8 + head, <= 80) sit on MMA M / TMEM
lanes, so each softmax thread owns one row: row max and sum stay thread-local.

16 warps, setmaxnreg 208 / 120 / 120 / 64 in the main loop:
  - warps 0..3:   softmax. Q, S and P live in TMEM (P overwrites its S tile).
  - warps 4..7:   K dequant, FP8 SW128 ring -> BF16 SW128 K-major SMEM.
  - warps 8..11:  V dequant, FP8 SW128 ring -> BF16 SW128 MN-major SMEM.
  - warps 12..15: 13 TMA K, 14 TMA V, 15 MMA, 12 idle.
SMEM: 2 x 32 KB FP8 ring + 2 x 32 KB BF16 K + 2 x 32 KB BF16 V (192 KB).

15 clusters x 8 CTAs split the 128-key tiles (the first total_tiles % 120 CTAs take
one more). Within a cluster each CTA merges one head over DSMEM; across
clusters the last to arrive merges FP32 partials from the workspace. K/V slots
>= seq_len are zeroed before dequant, so FP8 NaN never reaches 0 * NaN.
"""

from functools import cache
from types import SimpleNamespace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import (
    BFloat16,
    Boolean,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint32,
    Uint64,
    const_expr,
)
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.nvgpu import CacheEvictionPriority, CopyG2ROp, CopyUniversalOp
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from vllm.cute_utils import _tcgen05 as tcgen05
from vllm.cute_utils import cvt
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.host import (
    assert_not_capturing,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (
    e4m3x4_to_bf16x4,
    tma_load_2d,
)


@dsl_user_op
def bulk_copy_to_peer(dst, src, size: int, mbar, *, loc=None, ip=None) -> None:
    """cp.async.bulk of `size` bytes from this CTA's SMEM `src` to a peer's
    (`dst`, `mbar`: map_dsmem_ptr pointers), completing on the peer's mbarrier."""
    llvm.inline_asm(
        None,
        [Int32(p.toint()).ir_value(loc=loc, ip=ip) for p in (dst, src, mbar)]
        + [Int32(size).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes"
        " [$0], [$1], $3, [$2];",
        "r,r,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_ld_max_x32(row: Int32, col: Int32, *, loc=None, ip=None) -> tuple:
    """32 columns of this warp's TMEM lanes and their max in one op
    (tcgen05.ld.red, SM103 only; no CuTe or NVVM op for it)."""
    taddr = (Int32(row) << Int32(16)) | Int32(col)
    regs = ", ".join(f"${i}" for i in range(32))
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 33),
        [taddr.ir_value(loc=loc, ip=ip)],
        f"tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32 {{{regs}}}, $32, [$33];",
        ",".join(["=f"] * 33) + ",r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    vals = [
        Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(33)
    ]
    return vals[:32], vals[32]


def load_f32x4_cg(rows: cute.Tensor, z, chunk) -> cute.TensorSSA:
    """Dims [4 chunk, 4 chunk + 4) of cluster z's partial, through L2 (ld.global.cg):
    other SMs wrote it, so L1 may hold stale lines."""
    quad = cute.local_tile(rows[None, z], (4,), (chunk,))
    v = cute.arch.load(
        quad.iterator, ir.VectorType.get([4], Float32.mlir_type), cop="cg"
    )
    return cute.TensorSSA(v, (4,), Float32)


def fma4(w: Float32, v, acc: list) -> list:
    a0, a1 = cute.arch.fma_packed_f32x2((w, w), (v[0], v[1]), (acc[0], acc[1]))
    a2, a3 = cute.arch.fma_packed_f32x2((w, w), (v[2], v[3]), (acc[2], acc[3]))
    return [a0, a1, a2, a3]


# --- Constants ----------------------------------------------------------------

HEADS = 8
HEAD_DIM = 128
MAX_QT = 10
# The most 8-CTA clusters a 148-SM GPU runs in one wave (more spilled into a
# second wave); the cross-cluster merge keeps every cluster's row in registers.
MAX_CLUSTERS = 15
TILE = 128
FP8_STAGES = 2  # 32 KB each (K | V)
K_STAGES = 2  # 32 KB BF16 each
V_STAGES = 2
# More SMEM (3 FP8 stages) crosses into the 228 KB carveout and was slower;
# one V stage serializes V dequant against PV at long context.
SOFT_WARPS = 4
DEQ_K_WARP0 = 4
DEQ_V_WARP0 = 8
DEQ_WARPS = 4
CTRL_WARP0 = 12
TMA_K_WARP = 13
TMA_V_WARP = 14
MMA_WARP = 15
WARPS = 16
THREADS = 32 * WARPS
# 4 x 32 x (208 + 120 + 120 + 64) = 65,536 registers.
REG_SOFT = 208
REG_DEQ = 120
REG_CTRL = 64
REG_MERGE = 128

RESCALE = 16.0
BAR_TMEM = 1
BAR_MERGE = 2
NEG_BIG = -1e30
NEG_INF = float("-inf")
LOG2E = 1.4426950408889634
COUNTER_BYTES = 64
SW128_ROW = 128
HALF_BYTES = TILE * SW128_ROW  # 64 BF16 dims of a tile
MAX_TILES = 128  # SMEM block-table cache per CTA (direct loads above)
# KV pages hold exactly one 128-key tile (serving's page size for the FP8
# global layers): tile t is block-table entry t, loaded as one TMA box. Other
# page sizes only need unsupported() relaxed and the TMA side changed (tensor
# map box, _cache_block_table, _tma_loop); dequant and MMA are unaffected.
#   - page = n * TILE: tile t starts at row block_table[t // n] * page + (t % n) * TILE.
#   - page = TILE / n: load each tile as n boxes of `page` rows (a multiple of
#     8 for SW128) into consecutive ring rows, all on the stage's mbarrier;
#     cache one row per box; clamp boxes past seq_len to the last valid page.


def lse_merge_f32(lses, chunks) -> tuple:
    """Merge partials (log2-sum-exp `lses`, 4 normalized dims each in
    `chunks`): (max lse, sum of weights, weighted sum)."""
    mx = Float32(NEG_BIG)
    for lse in lses:
        mx = cute.arch.fmax(mx, lse)
    acc = [Float32(0.0)] * 4
    weight_sum = Float32(0.0)
    for lse, vals in zip(lses, chunks):
        w = cute.math.exp2(lse - mx, fastmath=True)
        weight_sum = weight_sum + w
        acc = fma4(w, vals, acc)
    return mx, weight_sum, acc


# --- Kernel -------------------------------------------------------------------


class ErgoGlobalAttnKernel:
    def __init__(self, num_clusters: int, ld_red: bool):
        assert 1 <= num_clusters <= MAX_CLUSTERS
        self.num_clusters = num_clusters
        self.ld_red = ld_red

    def _set_shapes(self, q_tokens: int, page: int, heads: int, head_dim: int) -> None:
        assert head_dim == HEAD_DIM and heads == HEADS
        assert 1 <= q_tokens <= MAX_QT
        assert page == TILE
        self.cluster_size = heads
        self.q_tokens = q_tokens
        self.heads = heads
        self.head_dim = head_dim
        self.q_rows = q_tokens * heads
        self.soft_warps = (self.q_rows + 31) // 32
        self.slot_bytes = _slot_bytes(head_dim)
        self.lse_off = 4 * head_dim

        self.fp8_stage_bytes = 2 * TILE * head_dim  # K | V
        self.stage_bytes = 2 * TILE * head_dim  # BF16 K or V
        self.smem_k = FP8_STAGES * self.fp8_stage_bytes
        self.smem_v = self.smem_k + K_STAGES * self.stage_bytes
        self.smem_bytes = self.smem_v + V_STAGES * self.stage_bytes

        # Merge buffers overlay the FP8 ring and BF16 K after the main loop.
        self.peer_bytes = q_tokens * self.slot_bytes
        self.smem_recv = -(-heads * self.peer_bytes // 1024) * 1024
        assert self.smem_recv + heads * self.peer_bytes <= self.smem_bytes

        # TMEM: Q as BF16 pairs [0, 64), S/P double buffer [64, 320), O [320, 448).
        self.tmem_q = 0
        self.tmem_s = head_dim // 2
        self.tmem_o = self.tmem_s + 2 * TILE

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        kv: cute.Tensor,
        block_table: cute.Tensor,
        seq_lens: cute.Tensor,
        out: cute.Tensor,
        workspace: cute.Tensor,
        scale_log2: Float32,
        v_scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        head_dim = kv.shape[3] // 2
        self._set_shapes(q.shape[0], kv.shape[2], q.shape[1] // head_dim, head_dim)
        kv_tmap = create_tensor_map_tiled(
            kv.iterator.toint(),
            Uint8,
            [2 * self.head_dim, kv.shape[0] * TILE],
            [2 * self.head_dim // 16],
            [self.head_dim, TILE],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        self.kernel(
            kv_tmap, q, block_table, seq_lens, out, workspace, scale_log2, v_scale
        ).launch(
            grid=(self.cluster_size * self.num_clusters, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(self.cluster_size, 1, 1),
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        kv_tmap: cutlass.GridConstant[TensorMap],
        q: cute.Tensor,
        block_table: cute.Tensor,
        seq_lens: cute.Tensor,
        out: cute.Tensor,
        workspace: cute.Tensor,
        scale_log2: Float32,
        v_scale: Float32,
    ) -> None:
        thread_idx, _, _ = cute.arch.thread_idx()
        cta_idx, _, _ = cute.arch.block_idx()
        # ptxas already treats this as warp-uniform (no BSSY around the role
        # branches); warp_idx() with make_warp_uniform measured 0.1-0.2 us slower.
        warp = thread_idx >> 5
        lane = thread_idx & 31
        cta_rank = cute.arch.block_idx_in_cluster()
        cluster_idx = cta_idx // self.cluster_size

        seq_len = seq_lens[0]
        total_tiles = (seq_len + TILE - 1) // TILE
        active_clusters = cutlass.min(
            Int32(self.num_clusters),
            cutlass.max(
                Int32(1), (total_tiles + self.cluster_size - 1) // self.cluster_size
            ),
        )
        # Idle clusters just exit: an exiting CTA counts as a PDL trigger.
        if cluster_idx < active_clusters:
            alloc = cutlass.memory.SmemAllocator()
            data_ptr = alloc.allocate(self.smem_bytes, byte_alignment=1024)
            s_tile_rows = alloc.allocate_tensor(
                Uint32, cute.make_layout(MAX_TILES), byte_alignment=4
            )
            s_tmem_base = alloc.allocate_tensor(
                Int32, cute.make_layout(1), byte_alignment=8
            )
            s_is_last = alloc.allocate_tensor(
                Int32, cute.make_layout(1), byte_alignment=4
            )
            # (active_clusters, cluster_idx) for the merge tail: re-read from
            # SMEM rather than held in registers across the setmaxnreg changes.
            s_merge_meta = alloc.allocate_tensor(
                Int32, cute.make_layout(2), byte_alignment=4
            )
            b_fp8_kfull = alloc.allocate_array(Int64, FP8_STAGES, byte_alignment=8)
            b_fp8_kempty = alloc.allocate_array(Int64, FP8_STAGES, byte_alignment=8)
            b_fp8_vfull = alloc.allocate_array(Int64, FP8_STAGES, byte_alignment=8)
            b_fp8_vempty = alloc.allocate_array(Int64, FP8_STAGES, byte_alignment=8)
            b_kfull = alloc.allocate_array(Int64, K_STAGES, byte_alignment=8)
            b_kempty = alloc.allocate_array(Int64, K_STAGES, byte_alignment=8)
            b_vfull = alloc.allocate_array(Int64, V_STAGES, byte_alignment=8)
            b_vempty = alloc.allocate_array(Int64, V_STAGES, byte_alignment=8)
            b_sfull = alloc.allocate_array(Int64, 2, byte_alignment=8)
            b_pfull = alloc.allocate_array(Int64, 2, byte_alignment=8)
            b_pfull_hi = alloc.allocate_array(Int64, 2, byte_alignment=8)
            b_odone = alloc.allocate_array(Int64, 2, byte_alignment=8)
            b_qfull = alloc.allocate_array(Int64, 1, byte_alignment=8)
            b_ofinal = alloc.allocate_array(Int64, 1, byte_alignment=8)
            b_recv = alloc.allocate_array(Int64, 1, byte_alignment=8)

            smem = Int32(data_ptr.toint())  # MMA descriptor addresses
            soft_threads = self.soft_warps * 32
            total_ctas = self.num_clusters * self.cluster_size
            # Fewer active clusters than num_clusters means <= 1 tile per CTA.
            # Otherwise the first total_tiles % total_ctas CTAs take one extra
            # tile, so the PDL-gated last tile (on the last CTA) never waits
            # behind an extra one.
            first_tile = cta_idx
            num_tiles = Int32(cta_idx < total_tiles)
            if active_clusters == Int32(self.num_clusters):
                base_t = total_tiles // Int32(total_ctas)
                rem_t = total_tiles % Int32(total_ctas)
                if cta_idx < rem_t:
                    first_tile = cta_idx * (base_t + Int32(1))
                    num_tiles = base_t + Int32(1)
                else:
                    first_tile = (
                        rem_t * (base_t + Int32(1)) + (cta_idx - rem_t) * base_t
                    )
                    num_tiles = base_t

            if warp == Int32(CTRL_WARP0):  # idle warp
                with cute.arch.elect_one():
                    nvvm.prefetch(kv_tmap.get_ptr().ir_value(), tensormap=True)
            if warp == Int32(TMA_K_WARP):
                self._cache_block_table(
                    block_table, s_tile_rows, lane, num_tiles, first_tile
                )
            if warp == Int32(TMA_V_WARP):
                with cute.arch.elect_one():
                    s_merge_meta[0] = active_clusters
                    s_merge_meta[1] = cluster_idx
                    for s in cutlass.range_constexpr(FP8_STAGES):
                        cute.arch.mbarrier_init(b_fp8_kfull + s, 1)
                        cute.arch.mbarrier_init(b_fp8_kempty + s, DEQ_WARPS * 32)
                        cute.arch.mbarrier_init(b_fp8_vfull + s, 1)
                        cute.arch.mbarrier_init(b_fp8_vempty + s, DEQ_WARPS * 32)
                    for s in cutlass.range_constexpr(K_STAGES):
                        cute.arch.mbarrier_init(b_kfull + s, DEQ_WARPS * 32)
                        cute.arch.mbarrier_init(b_kempty + s, 1)
                    for s in cutlass.range_constexpr(V_STAGES):
                        cute.arch.mbarrier_init(b_vfull + s, DEQ_WARPS * 32)
                        cute.arch.mbarrier_init(b_vempty + s, 1)
                    for b in cutlass.range_constexpr(2):
                        cute.arch.mbarrier_init(b_sfull + b, 1)
                        cute.arch.mbarrier_init(b_pfull + b, soft_threads)
                        cute.arch.mbarrier_init(b_pfull_hi + b, soft_threads)
                        cute.arch.mbarrier_init(b_odone + b, 1)
                    cute.arch.mbarrier_init(b_qfull, soft_threads)
                    cute.arch.mbarrier_init(b_ofinal, 1)
                    cute.arch.mbarrier_init(b_recv, 1)
                    cute.arch.mbarrier_init_fence()
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        b_recv, (self.cluster_size - 1) * self.peer_bytes
                    )
            cute.arch.barrier()

            new_from = seq_len - self.q_tokens
            tmem_bar_threads = 32 * (self.soft_warps + 1)

            # Peers' bulk copies into recv start once every thread of the cluster
            # has arrived. recv overlays the FP8 ring and BF16 K: the TMA, dequant
            # and MMA warps (their writers and readers) arrive only when done.
            tma_args = (
                data_ptr,
                kv_tmap.get_ptr(),
                block_table,
                s_tile_rows,
                num_tiles,
                first_tile,
            )
            if warp == Int32(TMA_K_WARP):
                cute.arch.setmaxregister_decrease(REG_CTRL)
                self._tma_loop(*tma_args, new_from, b_fp8_kfull, b_fp8_kempty, 0)
                cute.arch.cluster_arrive()
            elif warp == Int32(TMA_V_WARP):
                cute.arch.setmaxregister_decrease(REG_CTRL)
                self._tma_loop(*tma_args, new_from, b_fp8_vfull, b_fp8_vempty, 1)
                cute.arch.cluster_arrive()
            elif warp == Int32(MMA_WARP):
                cute.arch.setmaxregister_decrease(REG_CTRL)
                cute.arch.griddepcontrol_wait()
                tcgen05.alloc(s_tmem_base.iterator)
                cute.arch.relinquish_tmem_alloc_permit()
                tcgen05.fence_before_thread_sync()
                cute.arch.barrier_arrive(
                    barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads
                )
                tbase = s_tmem_base[0]
                if num_tiles > Int32(0):
                    cute.arch.mbarrier_wait(b_qfull, 0)
                    tcgen05.fence_after_thread_sync()
                    # S is double-buffered: QK of tile i + 1 runs ahead of PV of
                    # tile i.
                    qk_bars = (b_kfull, b_kempty, b_sfull)
                    pv_bars = (b_vfull, b_vempty, b_pfull, b_pfull_hi)
                    self._issue_qk(smem, tbase, Int32(0), *qk_bars)
                    for i in range(num_tiles - 1):
                        self._issue_qk(smem, tbase, i + 1, *qk_bars)
                        b_done = b_odone + i % 2
                        self._issue_pv(smem, tbase, i, Int32(i > 0), *pv_bars, b_done)
                    last = num_tiles - 1
                    self._issue_pv(
                        smem, tbase, last, Int32(last > 0), *pv_bars, b_ofinal
                    )
                    # Merge buffers overlay BF16 K: the last MMA must be done.
                    cute.arch.mbarrier_wait(b_ofinal, 0)
                cute.arch.cluster_arrive()
            elif warp >= Int32(CTRL_WARP0):  # idle
                cute.arch.setmaxregister_decrease(REG_CTRL)
                cute.arch.cluster_arrive_relaxed()
            elif warp >= Int32(DEQ_V_WARP0):
                cute.arch.setmaxregister_decrease(REG_DEQ)
                self._dequant_loop(
                    data_ptr,
                    warp - Int32(DEQ_V_WARP0),
                    lane,
                    num_tiles,
                    first_tile,
                    seq_len,
                    b_fp8_vfull,
                    b_fp8_vempty,
                    b_vfull,
                    b_vempty,
                    1,
                )
                cute.arch.fence_view_async_shared()
                cute.arch.cluster_arrive()
            elif warp >= Int32(DEQ_K_WARP0):
                cute.arch.setmaxregister_decrease(REG_DEQ)
                self._dequant_loop(
                    data_ptr,
                    warp - Int32(DEQ_K_WARP0),
                    lane,
                    num_tiles,
                    first_tile,
                    seq_len,
                    b_fp8_kfull,
                    b_fp8_kempty,
                    b_kfull,
                    b_kempty,
                    0,
                )
                cute.arch.fence_view_async_shared()
                cute.arch.cluster_arrive()
            elif warp >= Int32(self.soft_warps):  # idle: q_rows fill fewer warps
                cute.arch.setmaxregister_increase(REG_SOFT)
                cute.arch.cluster_arrive_relaxed()
            else:
                cute.arch.setmaxregister_increase(REG_SOFT)
                cute.arch.cluster_arrive_relaxed()
                cute.arch.griddepcontrol_wait()
                cute.arch.barrier(
                    barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads
                )
                tcgen05.fence_after_thread_sync()
                self._softmax(
                    data_ptr,
                    s_tmem_base[0],
                    q,
                    warp,
                    lane,
                    num_tiles,
                    first_tile,
                    new_from,
                    scale_log2,
                    (b_qfull, b_sfull, b_pfull, b_pfull_hi, b_odone, b_ofinal),
                )

            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.fence_view_async_shared()
            tcgen05.fence_before_thread_sync()
            cute.arch.barrier()
            if warp == Int32(MMA_WARP):
                tcgen05.fence_after_thread_sync()
                tcgen05.dealloc()

            # One register size for every warp, so the merge tail compiles once
            # at 128 registers without spills.
            if warp < Int32(SOFT_WARPS):
                cute.arch.setmaxregister_decrease(REG_MERGE)
            else:
                cute.arch.setmaxregister_increase(REG_MERGE)
            self._merge_tail(
                data_ptr,
                b_recv,
                s_is_last,
                thread_idx,
                warp,
                lane,
                cta_rank,
                s_merge_meta[1],
                s_merge_meta[0],
                out,
                workspace,
                v_scale,
            )

    def _smem_views(self, data_ptr) -> SimpleNamespace:
        def view(dtype, offset, layout):
            return cute.make_tensor(
                cute.recast_ptr(data_ptr + offset, dtype=dtype), layout
            )

        slot_f = self.slot_bytes // 4
        stages = (K_STAGES, V_STAGES)
        return SimpleNamespace(
            # FP8 ring [tile bytes, K | V, stage], TMA-swizzled (SW128).
            ring=cute.make_tensor(
                data_ptr, cute.make_layout((TILE * self.head_dim, 2, FP8_STAGES))
            ),
            # The ring as 16 B chunks: [word, chunk, key, K | V, stage].
            ring16=view(
                Uint32,
                0,
                cute.make_layout(
                    (4, 8, TILE, 2, FP8_STAGES),
                    stride=(1, 4, 32, 32 * TILE, 64 * TILE),
                ),
            ),
            # BF16 K / V stages as 16 B chunks: [word, chunk, key, half, stage].
            kv16=[
                view(
                    Uint32,
                    off,
                    cute.make_layout(
                        (4, 8, TILE, 2, n),
                        stride=(1, 4, 32, 32 * TILE, 64 * TILE),
                    ),
                )
                for off, n in zip((self.smem_k, self.smem_v), stages)
            ],
            # This CTA's partials by owner head: [dim | lse, token, head]; peer
            # partials land in recv [dim | lse, token, source rank].
            slot=view(
                Float32, 0, cute.make_layout((slot_f, self.q_tokens, self.heads))
            ),
            recv=view(
                Float32,
                self.smem_recv,
                cute.make_layout((slot_f, self.q_tokens, self.cluster_size)),
            ),
        )

    # --- TMA warps (one for K, one for V) -------------------------------------

    @cute.jit
    def _cache_block_table(
        self, block_table, s_tile_rows, lane, num_tiles, first_tile
    ) -> None:
        """KV cache row of each tile's first key, shared by both TMA warps."""
        if num_tiles <= Int32(MAX_TILES):
            # Rolled: unrolled, this prologue (which every warp waits on)
            # measured slower.
            for base in cutlass.range(0, num_tiles, 32, unroll=1):
                idx = base + lane
                if idx < num_tiles:
                    s_tile_rows[idx] = Uint32(block_table[0, first_tile + idx] * TILE)

    @cute.jit
    def _tma_loop(
        self,
        data_ptr,
        tmap_ptr,
        block_table,
        s_tile_rows,
        num_tiles,
        first_tile,
        new_from,
        b_full,
        b_empty,
        kv: cutlass.Constexpr[int],
    ) -> None:
        ring = self._smem_views(data_ptr).ring
        kv_tmap = tmap_ptr.toint()
        waited = Int32(0)
        for i in range(num_tiles):
            s = i % FP8_STAGES
            tile = first_tile + i
            if waited == Int32(0) and (tile + 1) * TILE > new_from:
                cute.arch.griddepcontrol_wait()
                waited = Int32(1)
            bar = b_full + s
            if i >= FP8_STAGES:
                cute.arch.mbarrier_wait(b_empty + s, ((i // FP8_STAGES) - 1) & 1)
            row = Int32(0)
            # A dynamic branch, not a ternary: only one of the two loads runs.
            if num_tiles <= Int32(MAX_TILES):  # noqa: SIM108
                row = Int32(s_tile_rows[i])
            else:
                row = block_table[0, tile] * TILE
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar, TILE * self.head_dim)
                tma_load_2d(
                    ring[None, kv, s].iterator.toint(),
                    kv_tmap,
                    Int32(kv * self.head_dim),
                    row,
                    bar.toint(),
                )

    # --- Dequant warps: FP8 SW128 ring -> BF16 SW128 SMEM ---------------------

    @cute.jit
    def _dequant_loop(
        self,
        data_ptr,
        dw,
        lane,
        num_tiles,
        first_tile,
        seq_len,
        b_fp8_full,
        b_fp8_empty,
        b_full,
        b_empty,
        kv: cutlass.Constexpr[int],
    ) -> None:
        """Warp dw converts keys 32 dw + 4 j + lane // 8 (j < 8). The 8 lanes of
        a key take one 16 B FP8 chunk each (16 dims) and write it to the two
        BF16 chunks of its 64-dim half; with the SW128 XOR (chunk ^ key % 8)
        every 8-lane phase hits 8 distinct bank groups on load and store."""
        sm = self._smem_views(data_ptr)
        src = sm.ring16[None, None, None, kv, None]  # [word, chunk, key, stage]
        dst = sm.kv16[kv]  # [word, chunk, key, half, stage]
        stages = K_STAGES if const_expr(kv == 0) else V_STAGES
        cp16 = cute.make_copy_atom(CopyUniversalOp(), Uint32, num_bits_per_copy=128)

        c8 = lane & 7  # FP8 chunk = dims [16 c8, 16 c8 + 16)
        half = c8 >> 2
        rk = (lane >> 3) ^ half  # spreads the two halves over the key % 8 XOR
        c2 = (c8 & 3) << 1  # first BF16 chunk in the half
        key0 = 32 * dw + rk
        fp8 = cute.make_rmem_tensor(cute.make_layout((4, 8)), Uint32)
        bf16 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)

        for i in range(num_tiles):
            fs = i % FP8_STAGES
            s = i % stages
            tile = first_tile + i
            cute.arch.mbarrier_wait(b_fp8_full + fs, (i // FP8_STAGES) & 1)
            # Load the whole share first and release the FP8 stage before
            # waiting for a free BF16 stage: TMA refills it meanwhile.
            for j in cutlass.range_constexpr(8):
                key = key0 + 4 * j  # key % 8 == rk ^ (4 if j odd)
                ch = c8 ^ rk ^ (4 * (j & 1))
                cute.copy(cp16, src[None, ch, key, fs], fp8[None, j])
            cute.arch.mbarrier_arrive(b_fp8_empty + fs)

            if i >= stages:
                cute.arch.mbarrier_wait(b_empty + s, ((i // stages) - 1) & 1)
            store = (cp16, fp8, bf16, dst[None, None, None, half, s], key0, rk, c2)
            if (tile + 1) * TILE <= seq_len:
                self._store_bf16(store, tile, seq_len, False)
            else:
                self._store_bf16(store, tile, seq_len, True)
            cute.arch.fence_view_async_shared()
            cute.arch.mbarrier_arrive(b_full + s)

    def _store_bf16(self, store, tile, seq_len, zero_tail: bool) -> None:
        """Widen the loaded FP8 chunks to BF16 and store them, zeroing keys
        >= seq_len on the tail tile."""
        cp16, fp8, bf16, dst, key0, rk, c2 = store
        for j in range(8):
            key = key0 + 4 * j
            rx = rk ^ (4 * (j & 1))
            valid = tile * TILE + key < seq_len
            for h in range(2):
                for k in range(2):
                    w = fp8[2 * h + k, j]
                    if zero_tail:
                        w = Uint32(cutlass.select_(valid, w, Uint32(0)))
                    bf16[2 * k], bf16[2 * k + 1] = e4m3x4_to_bf16x4(w)
                cute.copy(cp16, bf16, dst[None, (c2 + h) ^ rx, key])

    # --- MMA warp -------------------------------------------------------------

    @cute.jit
    def _issue_qk(self, smem, tbase, i, b_kfull, b_kempty, b_sfull) -> None:
        ks = i % K_STAGES
        b = i % 2
        cute.arch.mbarrier_wait(b_kfull + ks, (i // K_STAGES) & 1)
        tcgen05.fence_after_thread_sync()
        # K and V share one SMEM layout: [key, 64-dim half] SW128 rows. K is
        # read K-major here, V MN-major in PV.
        idesc = tcgen05.make_bf16_idesc(
            TILE, TILE, transpose_A=False, transpose_B=False
        )
        k_stage = smem + self.smem_k + ks * self.stage_bytes
        s_tmem = tbase + self.tmem_s + b * TILE
        for h in cutlass.range_constexpr(2):
            k_desc = tcgen05.make_sdesc_128B_swizzle(0) | Uint64(
                ((k_stage + h * HALF_BYTES) >> 4) & 0x3FFF
            )
            for k in cutlass.range_constexpr(4):
                acc = Int32(1) if const_expr(h > 0 or k > 0) else Int32(0)
                tcgen05.mma_ts_f16(
                    s_tmem,
                    tbase + self.tmem_q + 32 * h + 8 * k,
                    k_desc + 2 * k,
                    idesc,
                    acc,
                )
        tcgen05.commit(b_kempty + ks)
        tcgen05.commit(b_sfull + b)

    @cute.jit
    def _issue_pv(
        self, smem, tbase, i, acc_o, b_vfull, b_vempty, b_pfull, b_pfull_hi, b_done
    ) -> None:
        """PV over keys [0, 64) as soon as softmax has stored them, then [64, 128)."""
        vs = i % V_STAGES
        b = i % 2
        phase_p = (i // 2) & 1
        cute.arch.mbarrier_wait(b_pfull + b, phase_p)
        cute.arch.mbarrier_wait(b_vfull + vs, (i // V_STAGES) & 1)
        tcgen05.fence_after_thread_sync()
        idesc = tcgen05.make_bf16_idesc(TILE, TILE, transpose_A=False, transpose_B=True)
        v_stage = smem + self.smem_v + vs * self.stage_bytes
        # MN-major: the two 64-dim halves are HALF_BYTES apart.
        v_desc = tcgen05.make_sdesc_128B_swizzle(HALF_BYTES) | Uint64(
            (v_stage >> 4) & 0x3FFF
        )
        p_tmem = tbase + self.tmem_s + b * TILE
        for k in cutlass.range_constexpr(4):
            acc = Int32(1) if const_expr(k > 0) else acc_o
            tcgen05.mma_ts_f16(
                tbase + self.tmem_o, p_tmem + 8 * k, v_desc + 128 * k, idesc, acc
            )
        cute.arch.mbarrier_wait(b_pfull_hi + b, phase_p)
        tcgen05.fence_after_thread_sync()
        for k in cutlass.range_constexpr(4, 8):
            tcgen05.mma_ts_f16(
                tbase + self.tmem_o,
                p_tmem + 8 * k,
                v_desc + 128 * k,
                idesc,
                Int32(1),
            )
        tcgen05.commit(b_vempty + vs)
        tcgen05.commit(b_done)

    # --- Softmax warps --------------------------------------------------------

    @cute.jit
    def _prep_q(self, q, tbase, warp, lane) -> None:
        """This thread's Q row (token * heads + head) as BF16 pairs into TMEM
        columns [tmem_q, tmem_q + 64) of its lane: the QK MMA's A operand."""
        r = 32 * warp + lane
        q_by_row = cute.make_tensor(
            q.iterator,
            cute.make_layout((self.q_rows, self.head_dim), stride=(self.head_dim, 1)),
        )
        # Every Q byte is read once: skip L1.
        g2r = cute.make_copy_atom(
            CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=256,
            l1c_evict_priority=CacheEvictionPriority.NO_ALLOCATE,
        )
        frag = cute.make_rmem_tensor(cute.make_layout((self.head_dim,)), BFloat16)
        src = q_by_row[cutlass.min(r, Int32(self.q_rows - 1)), None]
        cute.copy(g2r, cute.flat_divide(src, (16,)), cute.flat_divide(frag, (16,)))
        words = cute.recast_tensor(frag, Float32)
        valid = r < Int32(self.q_rows)
        buf = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        for c in cutlass.range_constexpr(4):
            for k in cutlass.range_constexpr(16):
                buf[k] = cutlass.select_(valid, words[16 * c + k], Float32(0.0))
            tcgen05.st(32 * warp, tbase + self.tmem_q + 16 * c, "32x32b", 16, buf)
        tcgen05.wait_st()

    @cute.jit
    def _rescale_o(self, tmem_lane0, tbase, i, c_scale, b_odone) -> None:
        # O holds tile i - 1's PV once its commit lands. Waiting only when
        # rescaling is safe: the next commit to this barrier is PV of tile
        # i + 1, which needs this tile's P, so its parity cannot alias.
        cute.arch.mbarrier_wait(b_odone + ((i - 1) % 2), ((i - 1) // 2) & 1)
        tcgen05.fence_after_thread_sync()
        o_frag = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)
        for c in cutlass.range_constexpr(4):
            o_vals = tcgen05.ld(tmem_lane0, tbase + self.tmem_o + 32 * c, "32x32b", 32)
            tcgen05.wait_ld()
            for e in cutlass.range_constexpr(0, 32, 2):
                o_frag[e], o_frag[e + 1] = cute.arch.mul_packed_f32x2(
                    (o_vals[e], o_vals[e + 1]), (c_scale, c_scale)
                )
            tcgen05.st(tmem_lane0, tbase + self.tmem_o + 32 * c, "32x32b", 32, o_frag)
        tcgen05.wait_st()

    @cute.jit
    def _update_max(
        self, tmax, tmem_lane0, tbase, i, valid_row, neg_max, row_sum, b_odone
    ):
        """Lazy online softmax: move the running max only when some row of the
        warp grows by more than 2^RESCALE (always on the first tile). Returns
        (shift to add to this tile's scores, neg_max, row_sum)."""
        delta = Float32(0.0)
        need = (tmax > Float32(RESCALE)) if i > 0 else Boolean(True)
        if not valid_row:
            need = Boolean(False)
        if cute.arch.vote_any_sync(need):
            if i == 0:
                m_new = cute.arch.fmax(tmax, Float32(NEG_BIG))
                delta = -m_new
                neg_max = delta
            else:
                m_cur = -neg_max
                m_new = cute.arch.fmax(m_cur + tmax, m_cur)
                delta = m_cur - m_new
                c_scale = cute.math.exp2(delta, fastmath=True)
                neg_max = -m_new
                row_sum = row_sum * c_scale
                self._rescale_o(tmem_lane0, tbase, i, c_scale, b_odone)
        return delta, neg_max, row_sum

    def _exp_store_p(self, scores, tmem_lane0, s_col, row_sum, p_frag, b_pfull_b):
        """P = exp2(scores) as BF16 over S's first 64 columns; PV of keys
        [0, 64) starts once the first half is stored. `scores(k)` gives keys
        k, k + 1. Each branch inlines its own copy: the unmasked one stays a
        fused FMA -> exp2 stream with no score array."""
        sum0 = Float32(0.0)
        sum1 = Float32(0.0)
        for c in range(4):
            for e in range(16):
                x0, x1 = scores(32 * c + 2 * e)
                p0 = cute.math.exp2(x0, fastmath=True)
                p1 = cute.math.exp2(x1, fastmath=True)
                sum0, sum1 = cute.arch.add_packed_f32x2((sum0, sum1), (p0, p1))
                p_frag[e] = cvt.fp32x2_to_bf16x2(p0, p1).bitcast(Float32)
            tcgen05.st(tmem_lane0, s_col + 16 * c, "32x32b", 16, p_frag)
            if c == 1:
                tcgen05.wait_st()
                tcgen05.fence_before_thread_sync()
                cute.arch.mbarrier_arrive(b_pfull_b)
        return row_sum + (sum0 + sum1)

    @cute.jit
    def _softmax(
        self,
        data_ptr,
        tbase,
        q,
        warp,
        lane,
        num_tiles,
        first_tile,
        new_from,
        scale_log2,
        bars,
    ) -> None:
        b_qfull, b_sfull, b_pfull, b_pfull_hi, b_odone, b_ofinal = bars
        sm = self._smem_views(data_ptr)
        cp16 = cute.make_copy_atom(CopyUniversalOp(), Float32, num_bits_per_copy=128)
        r = 32 * warp + lane
        tmem_lane0 = 32 * warp
        valid_row = r < Int32(self.q_rows)
        token = r // self.heads
        slot = sm.slot[None, token, r % self.heads]
        lse_dim = self.lse_off // 4
        quad = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)

        if num_tiles == Int32(0):
            if valid_row:
                quad.fill(0.0)
                for c in cutlass.range_constexpr(self.head_dim // 4):
                    cute.copy(cp16, quad, cute.local_tile(slot, (4,), (c,)))
                slot[lse_dim] = Float32(NEG_BIG)
        else:
            self._prep_q(q, tbase, warp, lane)
            tcgen05.fence_before_thread_sync()
            cute.arch.mbarrier_arrive(b_qfull)

            neg_max = Float32(0.0)  # -(running max), log2 domain
            row_sum = Float32(0.0)
            s = cute.make_rmem_tensor(cute.make_layout((TILE,)), Float32)
            p_frag = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
            row_lim = new_from + token  # causal: last key this row sees

            for i in range(num_tiles):
                b = i % 2
                s_col = tbase + self.tmem_s + b * TILE
                cute.arch.mbarrier_wait(b_sfull + b, (i // 2) & 1)
                tcgen05.fence_after_thread_sync()
                tile_start = (first_tile + i) * TILE

                if const_expr(self.ld_red):
                    vs = []
                    raw_max = Float32(NEG_INF)
                    for c in cutlass.range_constexpr(4):
                        v, m = tmem_ld_max_x32(tmem_lane0, s_col + 32 * c)
                        vs.append(v)
                        raw_max = cute.arch.fmax(raw_max, m)
                    tcgen05.wait_ld()
                else:
                    vs = [
                        tcgen05.ld(tmem_lane0, s_col + 32 * c, "32x32b", 32)
                        for c in range(4)
                    ]
                    tcgen05.wait_ld()
                    raw_max = Float32(NEG_INF)
                    for c in cutlass.range_constexpr(4):
                        for e in cutlass.range_constexpr(32):
                            raw_max = cute.arch.fmax(raw_max, vs[c][e])

                if tile_start + TILE > new_from:
                    # Tiles holding the new keys: causal mask, then rescale.
                    tmax = Float32(NEG_INF)
                    for c in cutlass.range_constexpr(4):
                        for e in cutlass.range_constexpr(0, 32, 2):
                            k = 32 * c + e
                            x0, x1 = cute.arch.fma_packed_f32x2(
                                (vs[c][e], vs[c][e + 1]),
                                (scale_log2, scale_log2),
                                (neg_max, neg_max),
                            )
                            x0 = cutlass.select_(
                                tile_start + k <= row_lim, x0, Float32(NEG_INF)
                            )
                            x1 = cutlass.select_(
                                tile_start + k + 1 <= row_lim, x1, Float32(NEG_INF)
                            )
                            s[k] = x0
                            s[k + 1] = x1
                            tmax = cute.arch.fmax(tmax, cute.arch.fmax(x0, x1))
                    delta, neg_max, row_sum = self._update_max(
                        tmax, tmem_lane0, tbase, i, valid_row, neg_max, row_sum, b_odone
                    )
                    for k in cutlass.range_constexpr(0, TILE, 2):
                        s[k], s[k + 1] = cute.arch.add_packed_f32x2(
                            (s[k], s[k + 1]), (delta, delta)
                        )
                    row_sum = self._exp_store_p(
                        lambda k: (s[k], s[k + 1]),
                        tmem_lane0,
                        s_col,
                        row_sum,
                        p_frag,
                        b_pfull + b,
                    )
                else:
                    # Unmasked: rescale from the raw max first, then one pass.
                    _, neg_max, row_sum = self._update_max(
                        raw_max * scale_log2 + neg_max,
                        tmem_lane0,
                        tbase,
                        i,
                        valid_row,
                        neg_max,
                        row_sum,
                        b_odone,
                    )

                    def scaled(k, vs=vs, neg_max=neg_max):
                        v = vs[k // 32]
                        return cute.arch.fma_packed_f32x2(
                            (v[k % 32], v[k % 32 + 1]),
                            (scale_log2, scale_log2),
                            (neg_max, neg_max),
                        )

                    row_sum = self._exp_store_p(
                        scaled, tmem_lane0, s_col, row_sum, p_frag, b_pfull + b
                    )
                tcgen05.wait_st()
                tcgen05.fence_before_thread_sync()
                cute.arch.mbarrier_arrive(b_pfull_hi + b)

            # Epilogue: normalized O rows and their log2-sum-exp into slot.
            cute.arch.mbarrier_wait(b_ofinal, 0)
            tcgen05.fence_after_thread_sync()
            inv_sum = cutlass.select_(
                row_sum > Float32(0.0), cute.arch.rcp_approx(row_sum), Float32(0.0)
            )
            # Both halves in flight before one wait: the merge waits on this.
            ovs = [
                tcgen05.ld(tmem_lane0, tbase + self.tmem_o + 64 * c, "32x32b", 64)
                for c in range(2)
            ]
            tcgen05.wait_ld()
            for c in cutlass.range_constexpr(2):
                o_vals = ovs[c]
                if valid_row:
                    for e in cutlass.range_constexpr(16):
                        quad[0], quad[1] = cute.arch.mul_packed_f32x2(
                            (o_vals[4 * e], o_vals[4 * e + 1]), (inv_sum, inv_sum)
                        )
                        quad[2], quad[3] = cute.arch.mul_packed_f32x2(
                            (o_vals[4 * e + 2], o_vals[4 * e + 3]), (inv_sum, inv_sum)
                        )
                        cute.copy(
                            cp16, quad, cute.local_tile(slot, (4,), (16 * c + e,))
                        )
            if valid_row:
                slot[lse_dim] = cutlass.select_(
                    row_sum > Float32(0.0),
                    cute.math.log2(row_sum, fastmath=True) - neg_max,
                    Float32(NEG_BIG),
                )

    # --- Cluster & cross-cluster merge tail -----------------------------------

    @cute.jit
    def _merge_tail(
        self,
        data_ptr,
        b_recv,
        s_is_last,
        thread_idx,
        warp,
        lane,
        cta_rank,
        cluster_idx,
        active_clusters,
        out,
        workspace,
        v_scale,
    ) -> None:
        sm = self._smem_views(data_ptr)
        cute.arch.cluster_wait()
        if warp == Int32(0):
            with cute.arch.elect_one():
                # Staggered peer order so the 7 copies don't all target one CTA.
                for d in cutlass.range_constexpr(1, self.cluster_size):
                    peer = (cta_rank + Int32(d)) & Int32(self.cluster_size - 1)
                    bulk_copy_to_peer(
                        cute.arch.map_dsmem_ptr(
                            sm.recv[None, None, cta_rank].iterator, peer
                        ),
                        sm.slot[None, None, peer].iterator,
                        self.peer_bytes,
                        cute.arch.map_dsmem_ptr(b_recv, peer),
                    )
        cute.arch.mbarrier_wait(b_recv, 0)
        cute.arch.cluster_arrive_relaxed()

        # Cross-cluster workspace: ticket counters, then FP32 partials
        # [dim | lse, token, cluster, rank].
        counters = cute.make_tensor(
            cute.recast_ptr(workspace.iterator, dtype=Uint32),
            cute.make_layout(COUNTER_BYTES // 4),
        )
        parts = cute.make_tensor(
            cute.recast_ptr(workspace.iterator + COUNTER_BYTES, dtype=Float32),
            cute.make_layout(
                (
                    self.slot_bytes // 4,
                    self.q_tokens,
                    self.num_clusters,
                    self.cluster_size,
                )
            ),
        )
        merge_threads = self.q_tokens * 32
        if thread_idx < Int32(merge_threads):
            self._merge_cluster(
                sm,
                warp,
                lane,
                cta_rank,
                cluster_idx,
                active_clusters,
                parts,
                out,
                v_scale,
            )
            if active_clusters > Int32(1):
                # Only the merge threads wrote partials: a named barrier over them.
                cute.arch.barrier(barrier_id=BAR_MERGE, number_of_threads=merge_threads)
                if thread_idx == Int32(0):
                    arrived = cute.arch.atomic_add(
                        counters.iterator + cta_rank,
                        Uint32(1),
                        sem="acq_rel",
                        scope="gpu",
                    )
                    last = arrived == Uint32(active_clusters - 1)
                    if last:
                        cute.arch.atomic_exch(counters.iterator + cta_rank, Uint32(0))
                    s_is_last[0] = Int32(last)
                cute.arch.barrier(barrier_id=BAR_MERGE, number_of_threads=merge_threads)
                if s_is_last[0] != Int32(0):
                    self._merge_clusters(
                        parts, warp, lane, cta_rank, active_clusters, out, v_scale
                    )
        cute.arch.cluster_wait()

    @cute.jit
    def _merge_cluster(
        self,
        sm,
        warp,
        lane,
        cta_rank,
        cluster_idx,
        active_clusters,
        parts,
        out,
        v_scale,
    ) -> None:
        """Merge the cluster's 8 partials of this rank's head: one warp per
        token, 4 dims per lane. Our own partial never left slot."""
        lse_dim = self.lse_off // 4
        token = warp
        chunk = lane
        cp16 = cute.make_copy_atom(CopyUniversalOp(), Float32, num_bits_per_copy=128)
        slot_f = self.slot_bytes // 4
        lses = []
        chunks = []
        for src in cutlass.range_constexpr(self.cluster_size):
            # slot[:, :, src] and recv[:, :, src] sit smem_recv bytes apart.
            off = cutlass.select_(
                Int32(src) == cta_rank, Int32(0), Int32(self.smem_recv)
            )
            addr = sm.slot[None, token, src].iterator.toint() + off
            row = cute.make_tensor(
                cute.make_ptr(Float32, addr, cute.AddressSpace.smem, assumed_align=16),
                cute.make_layout(slot_f),
            )
            lses.append(row[lse_dim])
            v = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
            cute.copy(cp16, cute.local_tile(row, (4,), (chunk,)), v)
            chunks.append(v)
        mx, weight_sum, acc = lse_merge_f32(lses, chunks)
        if active_clusters == Int32(1):
            self._store_out(acc, weight_sum, v_scale, out, token, cta_rank, chunk)
        else:
            inv_sum = cutlass.select_(
                weight_sum > Float32(0.0),
                cute.arch.rcp_approx(weight_sum),
                Float32(0.0),
            )
            res = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
            for e in cutlass.range_constexpr(4):
                res[e] = acc[e] * inv_sum
            part = parts[None, token, cluster_idx, cta_rank]
            cute.copy(cp16, res, cute.local_tile(part, (4,), (chunk,)))
            if chunk == Int32(0):
                part[lse_dim] = cutlass.select_(
                    weight_sum > Float32(0.0),
                    mx + cute.math.log2(weight_sum, fastmath=True),
                    Float32(NEG_BIG),
                )

    @cute.jit
    def _merge_clusters(
        self, parts, warp, lane, cta_rank, active_clusters, out, v_scale
    ) -> None:
        """The last cluster to arrive merges every cluster's partial of this
        rank's head: one warp per token, 4 dims per lane. All loads go out
        before the reduction (one L2 round trip), predicated to the rows that
        were written: unwritten rows would miss L2 on the critical path."""
        token = warp
        chunk = lane
        rows = parts[None, token, None, cta_rank]  # [dim | lse, cluster]
        vbuf = cute.make_rmem_tensor(cute.make_layout((4, self.num_clusters)), Float32)
        vbuf.fill(0.0)
        lse_lane = Float32(NEG_BIG)
        if lane < active_clusters:
            lse_lane = Float32(
                cute.arch.load(
                    rows[None, lane].iterator + self.lse_off // 4, Float32, cop="cg"
                )
            )
        for z in cutlass.range_constexpr(self.num_clusters):
            if Int32(z) < active_clusters:
                vbuf[None, z].store(load_f32x4_cg(rows, z, chunk))
        mx = Float32(cute.arch.warp_redux_sync(lse_lane, "fmax"))
        w_lane = cutlass.select_(
            lane < active_clusters,
            cute.math.exp2(lse_lane - mx, fastmath=True),
            Float32(0.0),
        )
        weight_sum = w_lane
        for off in cutlass.range_constexpr(5):
            weight_sum = weight_sum + cute.arch.shuffle_sync_bfly(
                weight_sum, offset=1 << off
            )

        acc = [Float32(0.0)] * 4
        for z in cutlass.range_constexpr(self.num_clusters):
            acc = fma4(cute.arch.shuffle_sync(w_lane, offset=z), vbuf[None, z], acc)
        self._store_out(acc, weight_sum, v_scale, out, token, cta_rank, chunk)

    @cute.jit
    def _store_out(self, acc, weight_sum, v_scale, out, token, cta_rank, chunk) -> None:
        """Normalized dims [4 chunk, 4 chunk + 4) of this rank's head, as BF16."""
        inv_sum = cutlass.select_(
            weight_sum > Float32(0.0),
            cute.arch.rcp_approx(weight_sum) * v_scale,
            Float32(0.0),
        )
        res = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        for e in cutlass.range_constexpr(4):
            res[e] = acc[e] * inv_sum
        dst = cute.local_tile(
            out[token, None], (4,), (cta_rank * (self.head_dim // 4) + chunk,)
        )
        dst.store(res.load().to(BFloat16))


# --- Public API ---------------------------------------------------------------


def _slot_bytes(head_dim: int) -> int:
    """One partial row: head_dim FP32 dims, then its LSE (padded to 16 B)."""
    return 4 * head_dim + 16


@cache
def _workspace(
    device: int, num_clusters: int, heads: int, head_dim: int
) -> torch.Tensor:
    """Cross-cluster counters and FP32 partials, sized for MAX_QT tokens.
    Zeroed once; every launch resets its counters. Shared by all launches on
    the device, which therefore must not run concurrently (the decode graph
    runs its global layers one after another on one stream)."""
    nbytes = COUNTER_BYTES + heads * num_clusters * MAX_QT * _slot_bytes(head_dim)
    return torch.zeros(nbytes, dtype=torch.uint8, device=device)


def unsupported(
    kv_cache: torch.Tensor, q_tokens: int, heads: int, num_clusters: int = 15
) -> str | None:
    if not 1 <= q_tokens <= MAX_QT:
        return f"q_tokens={q_tokens} outside 1..{MAX_QT}"
    if heads != HEADS:
        return f"{heads} query heads per KV head, kernel needs {HEADS}"
    if not 1 <= num_clusters <= MAX_CLUSTERS:
        return f"num_clusters={num_clusters} outside 1..{MAX_CLUSTERS}"
    if kv_cache.dim() != 4 or kv_cache.dtype not in (torch.float8_e4m3fn, torch.uint8):
        return f"kv_cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    pages, hkv, page_slots, row = kv_cache.shape
    stride = kv_cache.stride()
    if not (
        hkv == 1
        and row == 2 * HEAD_DIM
        and page_slots == TILE
        and (pages <= 1 or stride[0] == page_slots * row)
        and stride[2:] == (row, 1)
        and kv_cache.data_ptr() % 32 == 0
    ):
        return f"kv_cache layout {tuple(kv_cache.shape)} {stride}"
    return None


@cache
def compile_global_attn(num_clusters: int, q_tokens: int, heads: int, head_dim: int):
    assert_not_capturing("Ergo global attention")
    width = heads * head_dim
    rows = make_fake_tensor(BFloat16, (q_tokens, width), (width, 1), assumed_align=32)
    row_bytes = 2 * head_dim
    kv = make_fake_tensor(
        Uint8,
        (cute.sym_int32(), 1, TILE, row_bytes),
        (TILE * row_bytes, TILE * row_bytes, row_bytes, 1),
        assumed_align=32,
    )
    _workspace(torch.accelerator.current_device_index(), num_clusters, heads, head_dim)
    ld_red = torch.cuda.get_device_capability() >= (10, 3)
    return cute.compile(
        ErgoGlobalAttnKernel(num_clusters, ld_red),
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
        options="--enable-tvm-ffi --ptxas-options=-O2",
    )


def ergo_global_attn(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    k_scale: float,
    v_scale: float,
    num_clusters: int = 15,
) -> torch.Tensor:
    """One request of q.shape[0] tokens: q and out [q_tokens, heads * head_dim] BF16
    contiguous (q 32B-aligned), kv_cache [pages, 1, 128, 2 * head_dim] FP8
    (tightly packed across pages), block_table [reqs, pages] int32, seq_lens
    [reqs] int32. Launches on one device share a workspace (allocated by
    compile_global_attn) and must not run concurrently. Under PDL, seq_lens,
    block_table, and historical KV (< seq_len - q_tokens) must be stable before
    launch; q and the final q_tokens KV rows are gated by griddepcontrol_wait."""
    head_dim = kv_cache.shape[3] // 2
    q_tokens, heads = q.shape[0], q.shape[1] // head_dim
    kernel = compile_global_attn(num_clusters, q_tokens, heads, head_dim)
    kernel(
        q,
        kv_cache.view(torch.uint8),
        block_table,
        seq_lens,
        out,
        _workspace(q.device.index, num_clusters, heads, head_dim),
        scale * k_scale * LOG2E,
        v_scale,
    )
    return out
