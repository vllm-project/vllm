# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo sliding-window verify-decode attention (SM100/103, BF16 KV HND).

Two register-clean CuTeDSL kernels, dispatched by the number of requests:
  - Low concurrency (`<= 8`): cluster-split `m16n8k16`
    (`ErgoSwaKernel`, 1 sub-page/warp, M=1..16) for the lowest latency.
  - High concurrency (`> 8`): single-KV-pass `tcgen05` (`ErgoSwaTcgen05Kernel`,
    TILE=64, 1x BF16 TMA read, zero cluster sync, zero merge kernel), switching
    from 1-CTA/SM (512 TMEM cols, double-buffered S/P) to 2-CTA/SM (256 TMEM
    cols) above one SM wave (`num_reqs > num_sms`).

The drafter's layers use `ErgoSplitSwaKernel` instead: the global attention's
split of all requests' keys over one CTA per SM, on a BF16 cache.
"""

from functools import cache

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
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import CacheEvictionPriority, CopyG2ROp, CopyUniversalOp
from cutlass.cute.nvgpu.warp import LdMatrix8x8x16bOp, StMatrix8x8x16bOp
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from vllm.cute_utils import _tcgen05 as tcgen05
from vllm.cute_utils import mma_sync
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.host import (
    assert_not_capturing,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (
    tma_load_2d,
)
from vllm.utils.platform_utils import num_compute_units

from . import global_attention as ga

# Both kernels assume 8 query heads per KV head of 128 dims.
HEAD_DIM = 128
HEADS = 8
SUBPAGE = 16  # Cluster-split MMA N-tile sub-page size
WARPS = 5
CHUNK = 16  # BF16 elements per thread per load: 32 B
LOG2E = 1.4426950408889634
NEG_BIG = -1e30
NEG_INF = float("-inf")

# High-concurrency tcgen05 single-KV-pass constants.
MAX_QT = 10
TILE = 64
K_STAGES = 3
V_STAGES = 3
HALF_BYTES = TILE * 128  # 64 keys x 64 BF16 dims x 2 B (SW128)
TILE_BYTES = 2 * HALF_BYTES
TC_TMA_K_WARP = 4
TC_TMA_V_WARP = 5
TC_MMA_WARP = 6
TC_IDLE_WARP = 7
TC_WARPS = 8
TC_THREADS = 32 * TC_WARPS
TC_BAR_TMEM = 1
TC_RESCALE = 16.0
# Up to this many requests the cluster-split kernel wins on latency.
CLUSTER_MAX_REQS = 8


def query_groups(query_rows: int) -> int:
    return (query_rows + 1) // 2


def supported_page_slots(page_slots: int) -> bool:
    return page_slots >= 8 and (page_slots & (page_slots - 1)) == 0


def unsupported_cache(kv_cache: torch.Tensor, window: int | None) -> str | None:
    if window is None or window <= 0:
        return "not a sliding-window layer"
    if kv_cache.dim() != 4 or kv_cache.dtype != torch.bfloat16:
        return f"kv_cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    return ga.unsupported_kv_layout(kv_cache, page_slots_ok=supported_page_slots)


def _cluster_supported(window: int, page_slots: int, query_rows: int) -> bool:
    max_subpages = (window + query_rows + SUBPAGE - 1) // SUBPAGE + 1
    return (
        1 <= query_rows <= 16
        and page_slots >= SUBPAGE
        and (page_slots & (page_slots - 1)) == 0
        and max_subpages <= 8 * WARPS
    )


def unsupported(
    kv_cache: torch.Tensor, window: int | None, query_rows: int, heads: int
) -> str | None:
    if (reason := unsupported_cache(kv_cache, window)) is not None:
        return reason
    assert window is not None  # `unsupported_cache` refuses None.
    page_slots = kv_cache.shape[2]
    if heads != HEADS:
        return f"{heads} query heads, kernel needs {HEADS}"
    if 1 <= query_rows <= MAX_QT or _cluster_supported(window, page_slots, query_rows):
        return None
    return f"query_rows={query_rows} window={window} unsupported"


class ErgoSwaKernel:
    """Low-concurrency cluster-split register-resident m16n8k16 SWA kernel."""

    def __init__(self, window: int, page_slots: int, query_rows: int) -> None:
        assert page_slots >= SUBPAGE and (page_slots & (page_slots - 1)) == 0
        self.window = window
        self.page_slots = page_slots
        self.query_rows = query_rows
        self.head_dim = HEAD_DIM
        self.halves = HEAD_DIM // 64
        self.heads = HEADS
        self.rows = 2 * HEADS
        self.cluster = HEADS
        self.rows_per_rank = self.rows // self.cluster
        self.slot = HEAD_DIM + 4
        self.push_bytes = 4 * (HEAD_DIM + 2)
        self.groups = query_groups(query_rows)

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        kv: cute.Tensor,
        bt: cute.Tensor,
        seq_lens: cute.Tensor,
        out: cute.Tensor,
        scale_log2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        num_reqs = seq_lens.shape[0]
        self.kernel(q, kv, bt, seq_lens, out, scale_log2).launch(
            grid=(num_reqs * (self.cluster * self.groups), 1, 1),
            block=(32 * WARPS, 1, 1),
            cluster=(self.cluster, 1, 1),
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        kv: cute.Tensor,
        bt: cute.Tensor,
        seq_lens: cute.Tensor,
        out: cute.Tensor,
        scale_log2: Float32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        rank = cute.arch.block_idx_in_cluster()
        c_idx = bx // self.cluster
        b = c_idx // self.groups
        rg = c_idx % self.groups
        g = lane >> 2
        t = lane & 3
        d, halves = self.head_dim, self.halves

        alloc = cutlass.memory.SmemAllocator()
        s_o = alloc.allocate_tensor(
            Float32,
            cute.make_ordered_layout((WARPS, self.rows, self.slot), order=(2, 1, 0)),
            byte_alignment=128,
        )
        s_m = alloc.allocate_tensor(
            Float32, cute.make_ordered_layout((WARPS, self.rows), order=(1, 0)), 16
        )
        s_l = alloc.allocate_tensor(
            Float32, cute.make_ordered_layout((WARPS, self.rows), order=(1, 0)), 16
        )
        s_recv = alloc.allocate_tensor(
            Float32,
            cute.make_ordered_layout(
                (self.rows_per_rank, self.cluster, self.slot), order=(2, 1, 0)
            ),
            byte_alignment=16,
        )
        s_v = alloc.allocate_tensor(
            BFloat16,
            cute.make_ordered_layout((WARPS, 16 * d), order=(1, 0)),
            byte_alignment=128,
        )
        mbar_ptr = alloc.allocate_array(cutlass.Int64, 1, byte_alignment=8)
        if tid == 0:
            cute.arch.mbarrier_init(mbar_ptr, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed(aligned=True)

        seq_len = seq_lens[b]
        last = (seq_len + SUBPAGE - 1) // SUBPAGE
        first_page = (
            cutlass.max(Int32(0), seq_len - self.query_rows - self.window + 1)
            // SUBPAGE
        )
        tail_page = cutlass.max(Int32(0), seq_len - self.query_rows) // SUBPAGE
        num_pages = cutlass.max(Int32(0), last - first_page)
        gw = rank * WARPS + warp
        pg = first_page + gw
        has_page = gw < num_pages

        n_active = cutlass.min(Int32(self.cluster), (num_pages + WARPS - 1) // WARPS)
        if tid == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(
                mbar_ptr, n_active * (self.rows_per_rank * self.push_bytes)
            )

        subs = self.page_slots // SUBPAGE
        entry = Int32(0)
        if has_page:
            entry = bt[b, pg // subs]
        kv_sub = cute.local_tile(
            kv[entry, 0, None, None], (SUBPAGE, 2 * d), (pg % subs, 0)
        )

        kv_frag = cute.make_rmem_tensor(
            cute.make_layout((CHUNK, halves, 2, 2)), BFloat16
        )
        kv_src = cute.make_tensor(
            kv_sub.iterator,
            cute.make_layout(
                (CHUNK, 4, halves, 2, 8, 2),
                stride=(1, CHUNK, 64, d, 2 * d, 16 * d),
            ),
        )[None, t, None, None, g, None]
        g2r = cute.make_copy_atom(
            CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=256,
            l1c_evict_priority=CacheEvictionPriority.NO_ALLOCATE,
        )

        if has_page and pg < tail_page:
            cute.copy(g2r, kv_src, kv_frag)

        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        if has_page and pg >= tail_page:
            cute.copy(g2r, kv_src, kv_frag)
            for j in cutlass.range_constexpr(2):
                if pg * SUBPAGE + 8 * j + g >= seq_len:
                    kv_frag[None, None, 1, j].fill(0.0)

        # Clamp the second token index for odd query_rows instead of branching:
        # a branch takes enough extra registers to halve occupancy.
        rows = [rg * self.rows + g, rg * self.rows + g + 8]
        q_frag = cute.make_rmem_tensor(cute.make_layout((CHUNK, halves, 2)), BFloat16)
        token0 = b * self.query_rows + 2 * rg
        token_stride = cute.assume(q.layout.stride[0], divby=CHUNK)
        token1 = (
            token0 + Int32(1)
            if const_expr(self.query_rows % 2 == 0)
            else token0 + Int32(2 * rg + 1 < self.query_rows)
        )
        for idx, tok in ((0, token0), (1, token1)):
            q_row = cute.make_tensor(
                q.iterator + cute.assume(tok * token_stride, divby=CHUNK),
                cute.make_layout(
                    (CHUNK, 4, halves, self.heads),
                    stride=(1, CHUNK, 64, d),
                ),
            )[None, t, None, g]
            cute.copy(g2r, q_row, q_frag[None, None, idx])

        lims = [
            cutlass.min(seq_len - 1, seq_len - self.query_rows + rows[i] // 8)
            for i in range(2)
        ]
        lows = [lims[i] - self.window + 1 for i in range(2)]

        o = cute.make_rmem_tensor(cute.make_layout((2, 2, d // 8)), Float32)
        o.fill(0.0)
        row_max = [Float32(NEG_BIG), Float32(NEG_BIG)]
        row_sum = [Float32(0.0), Float32(0.0)]

        if has_page:
            q_a = cute.make_tensor(
                q_frag.iterator,
                cute.make_layout(
                    ((2, 2, 2), 4, halves), stride=((1, CHUNK * halves, 2), 4, CHUNK)
                ),
            )
            s = [[], []]
            qk = cute.make_rmem_tensor(cute.make_layout((4, 2)), Float32)
            for j in cutlass.range_constexpr(2):
                qk.fill(0.0)
                for h in cutlass.range_constexpr(halves):
                    for k in cutlass.range_constexpr(4):
                        k_b = cute.local_tile(kv_frag[None, h, 0, j], (4,), (k,))
                        qk[None, k // 2].store(
                            mma_sync(q_a[None, k, h], k_b, qk[None, k // 2])
                        )
                for e in cutlass.range_constexpr(2):
                    key = pg * SUBPAGE + 2 * t + 8 * j + e
                    for i in cutlass.range_constexpr(2):
                        ok = (key <= lims[i]) & (key >= lows[i])
                        sc = qk[2 * i + e, 0] + qk[2 * i + e, 1]
                        s[i].append(cutlass.select_(ok, sc * scale_log2, NEG_INF))

            p = cute.make_rmem_tensor(cute.make_layout((2, 2, 2)), Float32)
            for i in cutlass.range_constexpr(2):
                mx = s[i][0]
                for idx in cutlass.range_constexpr(1, 4):
                    mx = cute.arch.fmax(mx, s[i][idx])
                for offset in cutlass.range_constexpr(2):
                    mx = cute.arch.fmax(
                        mx, cute.arch.shuffle_sync_bfly(mx, offset=1 << offset)
                    )
                row_max[i] = cute.arch.fmax(row_max[i], mx)
                for idx in cutlass.range_constexpr(4):
                    p[idx % 2, i, idx // 2] = cute.math.exp2(
                        s[i][idx] - row_max[i], fastmath=True
                    )
                    row_sum[i] = row_sum[i] + p[idx % 2, i, idx // 2]

            stsm = cute.make_copy_atom(StMatrix8x8x16bOp(num_matrices=4), BFloat16)
            ldsm = cute.make_copy_atom(
                LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16
            )
            v_frag = kv_frag[None, None, 1, None]
            vt_frag = cute.make_rmem_tensor(
                cute.make_layout((CHUNK, halves, 2)), BFloat16
            )
            v_flat = cute.flat_divide(v_frag, (8,))
            vt_flat = cute.flat_divide(vt_frag, (8,))
            lane_rows = cute.make_tensor(
                s_v[warp, None].iterator,
                cute.make_layout((8, 32, 4 * halves), stride=(1, 8, 256)),
            )[None, lane, None]
            groups = [
                (k, h, r) for r in range(2) for h in range(halves) for k in range(2)
            ]
            for grp, (k, h, r) in enumerate(groups):
                cute.copy(stsm, v_flat[None, k, h, r], lane_rows[None, grp])
            cute.arch.sync_warp()
            for grp, (k, h, r) in enumerate(groups):
                cute.copy(ldsm, lane_rows[None, grp], vt_flat[None, k, h, r])
            vt_b = cute.make_tensor(
                vt_frag.iterator,
                cute.make_layout(
                    ((2, 2), 8, halves), stride=((1, CHUNK * halves), 2, CHUNK)
                ),
            )

            p_a = p.load().to(BFloat16)
            for n in cutlass.range_constexpr(d // 8):
                o_n = o[None, None, n]
                o_n.store(mma_sync(p_a, vt_b[None, n % 8, n // 8], o_n))

        if rank < n_active:
            for offset in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(2):
                    row_sum[i] = row_sum[i] + cute.arch.shuffle_sync_bfly(
                        row_sum[i], offset=1 << offset
                    )
            o5 = cute.make_tensor(o.iterator, cute.make_layout((2, 2, 2, 4, halves)))
            for i in cutlass.range_constexpr(2):
                stash = cute.make_tensor(
                    s_o[warp, g + 8 * i, None].iterator,
                    cute.make_layout((2, 2, 4, 4, halves), stride=(1, 2, 4, 16, 64)),
                )[None, None, None, t, None]
                stash.store(o5[None, i, None, None, None].load())
            if t == 0:
                for i in cutlass.range_constexpr(2):
                    s_m[warp, g + 8 * i] = row_max[i]
                    s_l[warp, g + 8 * i] = row_sum[i]

            cute.arch.barrier()
            cute.arch.cluster_wait()

            if tid < self.rows * 8:
                row = tid // 8
                i8 = tid % 8
                ms = [s_m[w, row] for w in range(WARPS)]
                mx = ms[0]
                for w in cutlass.range_constexpr(1, WARPS):
                    mx = cute.arch.fmax(mx, ms[w])
                chunks = d // 32
                merged = cute.make_rmem_tensor(cute.make_layout((4, chunks)), Float32)
                merged.fill(0.0)
                ls = Float32(0.0)
                for w in cutlass.range_constexpr(WARPS):
                    sc = cute.math.exp2(ms[w] - mx, fastmath=True)
                    ls = sc * s_l[w, row] + ls
                    part = cute.make_tensor(
                        s_o[w, row, None].iterator,
                        cute.make_layout((4, 8, chunks), stride=(1, 4, 32)),
                    )[None, i8, None]
                    merged.store(sc * part.load() + merged.load())
                mergedw = cute.recast_tensor(merged, Int32)
                peer = row % self.cluster
                slot = s_recv[row // self.cluster, rank, None]
                for c in cutlass.range_constexpr(chunks):
                    cute.arch.store_async_dsmem(
                        cute.local_tile(slot, (4,), (i8 + 8 * c,)).iterator,
                        tuple(mergedw[k, c] for k in range(4)),
                        mbar_ptr,
                        peer,
                    )
                if i8 == 0:
                    ml = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                    ml[0] = mx
                    ml[1] = ls
                    mlw = cute.recast_tensor(ml, Int32)
                    cute.arch.store_async_dsmem(
                        cute.local_tile(slot, (2,), (d // 2,)).iterator,
                        (mlw[0], mlw[1]),
                        mbar_ptr,
                        peer,
                    )
        else:
            cute.arch.cluster_wait()

        if warp < self.rows_per_rank:
            cute.arch.mbarrier_wait(mbar_ptr, 0)
            recv = s_recv[warp, None, None]
            m_row = Float32(NEG_BIG)
            for k in range(n_active):
                m_row = cute.arch.fmax(m_row, recv[k, d])
            ls = Float32(0.0)
            row_acc = cute.make_rmem_tensor(cute.make_layout((2, 2)), Float32)
            row_acc.fill(0.0)
            for k in range(n_active):
                sc = cute.math.exp2(recv[k, d] - m_row, fastmath=True)
                ls = sc * recv[k, d + 1] + ls
                part_k = cute.make_tensor(
                    recv[k, None].iterator,
                    cute.make_layout((2, 32, 2), stride=(1, 2, 64)),
                )[None, lane, None]
                row_acc.store(sc * part_k.load() + row_acc.load())
            owned = rg * self.rows + warp * self.cluster + rank
            if owned // 8 < self.query_rows:
                token = b * self.query_rows + owned // 8
                out_row = cute.make_tensor(
                    out[token, None].iterator,
                    cute.make_layout(
                        (2, 32, 2, self.heads),
                        stride=(1, 2, 64, d),
                    ),
                )[None, lane, None, owned % 8]
                inv_ls = cutlass.select_(
                    ls > Float32(0.0), cute.arch.rcp_approx(ls), Float32(0.0)
                )
                out_row.store((row_acc.load() * inv_ls).to(BFloat16))


class ErgoSwaTcgen05Kernel:
    """High-concurrency single-KV-pass tcgen05 BF16 sliding-window decode
    kernel (a CTA per request, SW128 TMA into SMEM, direct BF16 out)."""

    def __init__(
        self,
        window: int,
        q_tokens: int,
        page_slots: int,
        ld_red: bool,
        two_cta: bool,
    ) -> None:
        assert 1 <= q_tokens <= MAX_QT
        assert supported_page_slots(page_slots)
        self.window = window
        self.q_tokens = q_tokens
        self.page_slots = page_slots
        self.ld_red = ld_red
        self.two_cta = two_cta
        self.s_stages = 1 if two_cta else 2
        self.tmem_cols = 256 if two_cta else 512
        # Only two CTAs per SM need setmaxregister.
        self.reg_softmax, self.reg_producer = 184, 72
        self.min_blocks = 2 if two_cta else 1

        self.tmem_q = 0
        self.tmem_s = HEAD_DIM // 2
        self.tmem_o = self.tmem_s + self.s_stages * TILE
        self.q_rows = q_tokens * HEADS
        self.softmax_warps = cute.ceil_div(self.q_rows, 32)
        self.pages_per_tile = TILE // page_slots if page_slots < TILE else 1
        self.tiles_per_page = page_slots // TILE if page_slots > TILE else 1
        self.box_rows = min(page_slots, TILE)

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        kv: cute.Tensor,
        block_table: cute.Tensor,
        seq_lens: cute.Tensor,
        out: cute.Tensor,
        scale_log2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        page_rows = Int32(kv.layout.stride[0] // (2 * HEAD_DIM))
        tma_rows = (kv.shape[0] - Int32(1)) * page_rows + Int32(self.page_slots)
        kv_tmap = create_tensor_map_tiled(
            kv.iterator.toint(),
            BFloat16,
            [2 * HEAD_DIM, tma_rows],
            [2 * HEAD_DIM // 8],
            [64, self.box_rows],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        self.kernel(
            kv_tmap, page_rows, q, block_table, seq_lens, out, scale_log2
        ).launch(
            grid=(seq_lens.shape[0], 1, 1),
            block=(TC_THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=self.min_blocks,
        )

    @cute.kernel
    def kernel(
        self,
        kv_tmap: cutlass.GridConstant[TensorMap],
        page_rows: Int32,
        q: cute.Tensor,
        block_table: cute.Tensor,
        seq_lens: cute.Tensor,
        out: cute.Tensor,
        scale_log2: Float32,
    ) -> None:
        req, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()

        seq_len = seq_lens[req]
        if seq_len <= Int32(0):
            cute.arch.griddepcontrol_wait()
            if warp < Int32(self.softmax_warps):
                r = 32 * warp + lane
                if r < Int32(self.q_rows):
                    self._store_zero_row(out, req, r)
            cute.arch.griddepcontrol_launch_dependents()
            nvvm.exit()

        first_key = cutlass.max(
            Int32(0), seq_len - Int32(self.q_tokens + self.window - 1)
        )
        first_tile = first_key // Int32(TILE)
        last_tile = (seq_len - Int32(1)) // Int32(TILE)
        num_tiles = last_tile - first_tile + Int32(1)

        alloc = cutlass.memory.SmemAllocator()
        tile_elems = TILE * HEAD_DIM
        k_smem = alloc.allocate_tensor(
            BFloat16, cute.make_layout((tile_elems, K_STAGES)), byte_alignment=1024
        )
        v_smem = alloc.allocate_tensor(
            BFloat16, cute.make_layout((tile_elems, V_STAGES)), byte_alignment=1024
        )
        s_tmem_base = alloc.allocate_tensor(
            Int32, cute.make_layout(1), byte_alignment=8
        )
        k_full_mbar = alloc.allocate_array(Int64, K_STAGES, byte_alignment=8)
        k_empty_mbar = alloc.allocate_array(Int64, K_STAGES, byte_alignment=8)
        v_tma_mbar = alloc.allocate_array(Int64, 1, byte_alignment=8)
        v_full_mbar = alloc.allocate_array(Int64, V_STAGES, byte_alignment=8)
        v_empty_mbar = alloc.allocate_array(Int64, V_STAGES, byte_alignment=8)
        s_full_mbar = alloc.allocate_array(Int64, self.s_stages, byte_alignment=8)
        p_full_mbar = alloc.allocate_array(Int64, self.s_stages, byte_alignment=8)
        o_done_mbar = alloc.allocate_array(Int64, self.s_stages, byte_alignment=8)
        q_full_mbar = alloc.allocate_array(Int64, 1, byte_alignment=8)
        o_read_mbar = alloc.allocate_array(Int64, 1, byte_alignment=8)

        softmax_threads = self.softmax_warps * 32
        if warp == Int32(TC_IDLE_WARP):
            with cute.arch.elect_one():
                nvvm.prefetch(kv_tmap.get_ptr().ir_value(), tensormap=True)
        if warp == Int32(TC_TMA_V_WARP):
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(K_STAGES):
                    cute.arch.mbarrier_init(k_full_mbar + s, 1)
                    cute.arch.mbarrier_init(k_empty_mbar + s, 1)
                cute.arch.mbarrier_init(v_tma_mbar, 1)
                for s in cutlass.range_constexpr(V_STAGES):
                    cute.arch.mbarrier_init(v_full_mbar + s, 1)
                    cute.arch.mbarrier_init(v_empty_mbar + s, 1)
                for b in cutlass.range_constexpr(self.s_stages):
                    cute.arch.mbarrier_init(s_full_mbar + b, 1)
                    cute.arch.mbarrier_init(p_full_mbar + b, softmax_threads)
                    cute.arch.mbarrier_init(o_done_mbar + b, 1)
                cute.arch.mbarrier_init(q_full_mbar, softmax_threads)
                cute.arch.mbarrier_init(o_read_mbar, softmax_threads)
                cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        tmem_bar_threads = 32 * (self.softmax_warps + 1)

        if warp == Int32(TC_TMA_K_WARP):
            if const_expr(self.two_cta):
                cute.arch.setmaxregister_decrease(self.reg_producer)
            self._tma_k_loop(
                k_smem,
                kv_tmap,
                page_rows,
                block_table,
                req,
                seq_len,
                first_tile,
                num_tiles,
                k_full_mbar,
                k_empty_mbar,
            )
        elif warp == Int32(TC_TMA_V_WARP):
            if const_expr(self.two_cta):
                cute.arch.setmaxregister_decrease(self.reg_producer)
            self._tma_v_loop(
                v_smem,
                kv_tmap,
                page_rows,
                block_table,
                req,
                seq_len,
                first_tile,
                num_tiles,
                lane,
                v_tma_mbar,
                v_full_mbar,
                v_empty_mbar,
            )
        elif warp == Int32(TC_MMA_WARP):
            if const_expr(self.two_cta):
                cute.arch.setmaxregister_decrease(self.reg_producer)
            cute.arch.griddepcontrol_wait()
            tcgen05.alloc(s_tmem_base.iterator, num_cols=self.tmem_cols)
            cute.arch.relinquish_tmem_alloc_permit()
            tcgen05.fence_before_thread_sync()
            cute.arch.barrier_arrive(
                barrier_id=TC_BAR_TMEM, number_of_threads=tmem_bar_threads
            )
            tbase = s_tmem_base[0]
            cute.arch.mbarrier_wait(q_full_mbar, 0)
            tcgen05.fence_after_thread_sync()
            if const_expr(self.s_stages == 2):
                self._issue_qk(
                    k_smem, tbase, Int32(0), k_full_mbar, k_empty_mbar, s_full_mbar
                )
                for i in cutlass.range(0, num_tiles - 1, unroll=1):
                    self._issue_qk(
                        k_smem, tbase, i + 1, k_full_mbar, k_empty_mbar, s_full_mbar
                    )
                    self._issue_pv(
                        v_smem,
                        tbase,
                        i,
                        i == 0,
                        v_full_mbar,
                        v_empty_mbar,
                        p_full_mbar,
                        o_done_mbar,
                    )
                last = num_tiles - 1
                self._issue_pv(
                    v_smem,
                    tbase,
                    last,
                    last == 0,
                    v_full_mbar,
                    v_empty_mbar,
                    p_full_mbar,
                    o_done_mbar,
                )
            else:
                for i in cutlass.range(0, num_tiles, unroll=1):
                    self._issue_qk(
                        k_smem, tbase, i, k_full_mbar, k_empty_mbar, s_full_mbar
                    )
                    self._issue_pv(
                        v_smem,
                        tbase,
                        i,
                        i == 0,
                        v_full_mbar,
                        v_empty_mbar,
                        p_full_mbar,
                        o_done_mbar,
                    )
            cute.arch.mbarrier_wait(o_read_mbar, 0)
            tcgen05.fence_after_thread_sync()
            tcgen05.dealloc(tbase, num_cols=self.tmem_cols)
        elif warp == Int32(TC_IDLE_WARP):
            if const_expr(self.two_cta):
                cute.arch.setmaxregister_decrease(self.reg_producer)
        elif warp >= Int32(self.softmax_warps):
            if const_expr(self.two_cta):
                cute.arch.setmaxregister_increase(self.reg_softmax)
        else:
            if const_expr(self.two_cta):
                cute.arch.setmaxregister_increase(self.reg_softmax)
            cute.arch.griddepcontrol_wait()
            cute.arch.barrier(
                barrier_id=TC_BAR_TMEM, number_of_threads=tmem_bar_threads
            )
            tcgen05.fence_after_thread_sync()
            self._softmax(
                s_tmem_base[0],
                q,
                out,
                req,
                seq_len,
                first_tile,
                num_tiles,
                warp,
                lane,
                scale_log2,
                (q_full_mbar, s_full_mbar, p_full_mbar, o_done_mbar, o_read_mbar),
            )

        cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _load_tile_tma(
        self,
        dst_base,
        tmap_addr,
        page_rows,
        block_table,
        req,
        tile,
        last_page,
        mbar_addr,
        kv_col: int,
    ) -> None:
        if const_expr(self.pages_per_tile > 1):
            for p in cutlass.range_constexpr(self.pages_per_tile):
                page_idx = tile * Int32(self.pages_per_tile) + Int32(p)
                if const_expr(p > 0):
                    page_idx = cutlass.min(page_idx, last_page)
                page = block_table[req, page_idx]
                row = page * page_rows
                row_off = Int32(p * self.box_rows * 128)
                tma_load_2d(
                    dst_base + row_off, tmap_addr, Int32(kv_col), row, mbar_addr
                )
                tma_load_2d(
                    dst_base + Int32(HALF_BYTES) + row_off,
                    tmap_addr,
                    Int32(kv_col + 64),
                    row,
                    mbar_addr,
                )
        else:
            page_idx = (
                tile // Int32(self.tiles_per_page)
                if const_expr(self.tiles_per_page > 1)
                else tile
            )
            sub = (
                (tile % Int32(self.tiles_per_page)) * Int32(TILE)
                if const_expr(self.tiles_per_page > 1)
                else Int32(0)
            )
            page = block_table[req, page_idx]
            row = page * page_rows + sub
            tma_load_2d(dst_base, tmap_addr, Int32(kv_col), row, mbar_addr)
            tma_load_2d(
                dst_base + Int32(HALF_BYTES),
                tmap_addr,
                Int32(kv_col + 64),
                row,
                mbar_addr,
            )

    @cute.jit
    def _tma_k_loop(
        self,
        k_smem,
        kv_tmap,
        page_rows,
        block_table,
        req,
        seq_len,
        first_tile,
        num_tiles,
        k_full_mbar,
        k_empty_mbar,
    ) -> None:
        tmap_addr = kv_tmap.get_ptr().toint()
        last_page = (
            (seq_len - Int32(1)) // Int32(self.page_slots)
            if const_expr(self.pages_per_tile > 1)
            else Int32(0)
        )
        waited = Int32(0)
        for i in cutlass.range(0, num_tiles, unroll=1):
            tile = first_tile + i
            if waited == Int32(0) and (tile + Int32(1)) * Int32(TILE) > seq_len - Int32(
                self.q_tokens
            ):
                cute.arch.griddepcontrol_wait()
                waited = Int32(1)
            s = i % K_STAGES
            if i >= K_STAGES:
                cute.arch.mbarrier_wait(k_empty_mbar + s, ((i // K_STAGES) - 1) & 1)
            mbar = k_full_mbar + s
            dst_base = Int32(k_smem[None, s].iterator.toint())
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mbar, TILE_BYTES)
                self._load_tile_tma(
                    dst_base,
                    tmap_addr,
                    page_rows,
                    block_table,
                    req,
                    tile,
                    last_page,
                    mbar.toint(),
                    0,
                )

    @cute.jit
    def _tma_v_loop(
        self,
        v_smem,
        kv_tmap,
        page_rows,
        block_table,
        req,
        seq_len,
        first_tile,
        num_tiles,
        lane,
        v_tma_mbar,
        v_full_mbar,
        v_empty_mbar,
    ) -> None:
        tmap_addr = kv_tmap.get_ptr().toint()
        last_page = (
            (seq_len - Int32(1)) // Int32(self.page_slots)
            if const_expr(self.pages_per_tile > 1)
            else Int32(0)
        )
        v_u32 = cute.make_tensor(
            cute.recast_ptr(v_smem.iterator, dtype=Uint32),
            cute.make_layout(
                (32, TILE, 2, V_STAGES),
                stride=(1, 32, 32 * TILE, 64 * TILE),
            ),
        )
        waited = Int32(0)
        for i in cutlass.range(0, num_tiles, unroll=1):
            tile = first_tile + i
            if waited == Int32(0) and (tile + Int32(1)) * Int32(TILE) > seq_len - Int32(
                self.q_tokens
            ):
                cute.arch.griddepcontrol_wait()
                waited = Int32(1)
            s = i % V_STAGES
            if i >= V_STAGES:
                cute.arch.mbarrier_wait(v_empty_mbar + s, ((i // V_STAGES) - 1) & 1)
            dst_base = Int32(v_smem[None, s].iterator.toint())
            if (tile + Int32(1)) * Int32(TILE) <= seq_len:
                mbar = v_full_mbar + s
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar, TILE_BYTES)
                    self._load_tile_tma(
                        dst_base,
                        tmap_addr,
                        page_rows,
                        block_table,
                        req,
                        tile,
                        last_page,
                        mbar.toint(),
                        HEAD_DIM,
                    )
            else:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(v_tma_mbar, TILE_BYTES)
                    self._load_tile_tma(
                        dst_base,
                        tmap_addr,
                        page_rows,
                        block_table,
                        req,
                        tile,
                        last_page,
                        v_tma_mbar.toint(),
                        HEAD_DIM,
                    )
                cute.arch.mbarrier_wait(v_tma_mbar, 0)
                # Zero unwritten V rows >= seq_len (SW128 stays within each 128 B row).
                valid = seq_len - tile * Int32(TILE)
                for k in cutlass.range(valid, TILE, unroll=1):
                    v_u32[lane, k, 0, s] = Uint32(0)
                    v_u32[lane, k, 1, s] = Uint32(0)
                cute.arch.sync_warp()
                cute.arch.fence_view_async_shared()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(v_full_mbar + s)

    @cute.jit
    def _issue_qk(
        self, k_smem, tbase, i, k_full_mbar, k_empty_mbar, s_full_mbar
    ) -> None:
        ks = i % K_STAGES
        b = (i & 1) if const_expr(self.s_stages > 1) else Int32(0)
        cute.arch.mbarrier_wait(k_full_mbar + ks, (i // K_STAGES) & 1)
        tcgen05.fence_after_thread_sync()
        idesc = tcgen05.make_bf16_idesc(128, TILE, transpose_A=False, transpose_B=False)
        k_stage = Int32(k_smem[None, ks].iterator.toint())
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
        tcgen05.commit(k_empty_mbar + ks)
        tcgen05.commit(s_full_mbar + b)

    @cute.jit
    def _issue_pv(
        self,
        v_smem,
        tbase,
        i,
        starts,
        v_full_mbar,
        v_empty_mbar,
        p_full_mbar,
        o_done_mbar,
    ) -> None:
        vs = i % V_STAGES
        b = (i & 1) if const_expr(self.s_stages > 1) else Int32(0)
        phase_p = ((i >> 1) & 1) if const_expr(self.s_stages > 1) else (i & 1)
        cute.arch.mbarrier_wait(p_full_mbar + b, phase_p)
        cute.arch.mbarrier_wait(v_full_mbar + vs, (i // V_STAGES) & 1)
        tcgen05.fence_after_thread_sync()
        idesc = tcgen05.make_bf16_idesc(128, 128, transpose_A=False, transpose_B=True)
        v_stage = Int32(v_smem[None, vs].iterator.toint())
        v_desc = tcgen05.make_sdesc_128B_swizzle(HALF_BYTES) | Uint64(
            (v_stage >> 4) & 0x3FFF
        )
        p_tmem = tbase + self.tmem_s + b * TILE
        for k in cutlass.range_constexpr(4):
            acc = Int32(1) if const_expr(k > 0) else Int32(not starts)
            tcgen05.mma_ts_f16(
                tbase + self.tmem_o, p_tmem + 8 * k, v_desc + 128 * k, idesc, acc
            )
        tcgen05.commit(v_empty_mbar + vs)
        if i >= self.s_stages:
            cute.arch.mbarrier_wait(o_done_mbar + b, phase_p ^ 1)
        tcgen05.commit(o_done_mbar + b)

    @cute.jit
    def _softmax(
        self,
        tbase,
        q,
        out,
        req,
        seq_len,
        first_tile,
        num_tiles,
        warp,
        lane,
        scale_log2,
        mbars,
    ) -> None:
        q_full_mbar, s_full_mbar, p_full_mbar, o_done_mbar, o_read_mbar = mbars
        r = 32 * warp + lane
        tmem_lane0 = 32 * warp
        valid_row = r < Int32(self.q_rows)
        token = r // HEADS
        s = cute.make_rmem_tensor(cute.make_layout((TILE,)), Float32)

        self._load_q(q, req, tbase, tmem_lane0, r, valid_row, q_full_mbar)

        neg_max = Float32(-NEG_BIG)
        row_sum = Float32(0.0)
        new_from = seq_len - Int32(self.q_tokens)
        win_safe_from = seq_len - Int32(self.window)
        row_lim = new_from + token
        row_low = row_lim - Int32(self.window - 1)

        for i in cutlass.range(0, num_tiles, unroll=1):
            starts = i == 0
            b = (i & 1) if const_expr(self.s_stages > 1) else Int32(0)
            s_col = tbase + self.tmem_s + b * TILE
            phase_s = ((i >> 1) & 1) if const_expr(self.s_stages > 1) else (i & 1)
            cute.arch.mbarrier_wait(s_full_mbar + b, phase_s)
            tcgen05.fence_after_thread_sync()
            tile_start = (first_tile + i) * Int32(TILE)

            if const_expr(self.ld_red):
                v0, raw_max = tcgen05.ld_red_max(tmem_lane0, s_col, 64)
                tcgen05.wait_ld()
            else:
                v0 = tcgen05.ld(tmem_lane0, s_col, "32x32b", 64)
                tcgen05.wait_ld()
                raw_max = Float32(NEG_INF)
                for k in cutlass.range_constexpr(64):
                    raw_max = cute.arch.fmax(raw_max, v0[k])

            if tile_start < win_safe_from or tile_start + Int32(TILE) > new_from:
                tmax = Float32(NEG_INF)
                for e in cutlass.range_constexpr(0, TILE, 2):
                    x0, x1 = cute.arch.mul_packed_f32x2(
                        (v0[e], v0[e + 1]), (scale_log2, scale_log2)
                    )
                    k0 = tile_start + Int32(e)
                    k1 = k0 + Int32(1)
                    x0 = cutlass.select_(
                        (k0 <= row_lim) & (k0 >= row_low), x0, Float32(NEG_INF)
                    )
                    x1 = cutlass.select_(
                        (k1 <= row_lim) & (k1 >= row_low), x1, Float32(NEG_INF)
                    )
                    s[e] = x0
                    s[e + 1] = x1
                    tmax = cute.arch.fmax(tmax, cute.arch.fmax(x0, x1))
                neg_max, row_sum = self._update_max(
                    tmax,
                    tmem_lane0,
                    tbase,
                    i,
                    starts,
                    valid_row,
                    neg_max,
                    row_sum,
                    o_done_mbar,
                )
                for k in cutlass.range_constexpr(0, TILE, 2):
                    s[k], s[k + 1] = cute.arch.add_packed_f32x2(
                        (s[k], s[k + 1]), (neg_max, neg_max)
                    )
                row_sum = self._exp_store_p(
                    lambda k: (s[k], s[k + 1]), tmem_lane0, s_col, row_sum
                )
            else:
                neg_max, row_sum = self._update_max(
                    raw_max * scale_log2,
                    tmem_lane0,
                    tbase,
                    i,
                    starts,
                    valid_row,
                    neg_max,
                    row_sum,
                    o_done_mbar,
                )

                def scaled(k, v0=v0, neg_max=neg_max):
                    return cute.arch.fma_packed_f32x2(
                        (v0[k], v0[k + 1]),
                        (scale_log2, scale_log2),
                        (neg_max, neg_max),
                    )

                row_sum = self._exp_store_p(scaled, tmem_lane0, s_col, row_sum)

            tcgen05.wait_st()
            tcgen05.fence_before_thread_sync()
            cute.arch.mbarrier_arrive(p_full_mbar + b)

        last = num_tiles - 1
        last_b = (last & 1) if const_expr(self.s_stages > 1) else Int32(0)
        last_p = ((last >> 1) & 1) if const_expr(self.s_stages > 1) else (last & 1)
        cute.arch.mbarrier_wait(o_done_mbar + last_b, last_p)
        tcgen05.fence_after_thread_sync()
        inv_sum = cutlass.select_(
            row_sum > Float32(0.0), cute.arch.rcp_approx(row_sum), Float32(0.0)
        )
        for c in cutlass.range_constexpr(2):
            o_vals = tcgen05.ld(tmem_lane0, tbase + self.tmem_o + 64 * c, "32x32b", 64)
            tcgen05.wait_ld()
            if valid_row:
                self._store_o_half(out, req, r, c, o_vals, inv_sum)
        tcgen05.fence_before_thread_sync()
        cute.arch.mbarrier_arrive(o_read_mbar)

    _load_q = ga._SplitKvAttnBase._load_q

    @cute.jit
    def _update_max(
        self,
        tmax,
        tmem_lane0,
        tbase,
        i,
        starts,
        valid_row,
        neg_max,
        row_sum,
        o_done_mbar,
    ):
        m_cur = -neg_max
        need = (tmax > m_cur + Float32(TC_RESCALE)) if not starts else Boolean(True)
        if not valid_row:
            need = Boolean(False)
        if cute.arch.vote_any_sync(need):
            if starts:
                m_new = cute.arch.fmax(tmax, Float32(NEG_BIG))
                neg_max = -m_new
            else:
                m_new = cute.arch.fmax(tmax, m_cur)
                c_scale = cute.math.exp2(m_cur - m_new, fastmath=True)
                neg_max = -m_new
                row_sum = row_sum * c_scale
                prev = i - 1
                prev_b = (prev & 1) if const_expr(self.s_stages > 1) else Int32(0)
                prev_p = (
                    ((prev >> 1) & 1) if const_expr(self.s_stages > 1) else (prev & 1)
                )
                cute.arch.mbarrier_wait(o_done_mbar + prev_b, prev_p)
                tcgen05.fence_after_thread_sync()
                for c in cutlass.range_constexpr(4):
                    o_col = tbase + self.tmem_o + 32 * c
                    o_vals = tcgen05.ld(tmem_lane0, o_col, "32x32b", 32)
                    tcgen05.wait_ld()
                    tcgen05.st(tmem_lane0, o_col, "32x32b", 32, o_vals * c_scale)
                tcgen05.wait_st()
        return neg_max, row_sum

    def _exp_store_p(self, scores, tmem_lane0, s_col, row_sum):
        p = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        p_bf16 = cute.make_rmem_tensor(cute.make_layout((32,)), BFloat16)
        sum0 = Float32(0.0)
        sum1 = Float32(0.0)
        for c in range(2):
            for g in range(4):
                for e in range(0, 8, 2):
                    x0, x1 = scores(32 * c + 8 * g + e)
                    p[e] = cute.math.exp2(x0, fastmath=True)
                    p[e + 1] = cute.math.exp2(x1, fastmath=True)
                    sum0, sum1 = cute.arch.add_packed_f32x2(
                        (sum0, sum1), (p[e], p[e + 1])
                    )
                cute.local_tile(p_bf16, (8,), (g,)).store(p.load().to(BFloat16))
            tcgen05.st(tmem_lane0, s_col + 16 * c, "32x32b", 16, p_bf16)
        return row_sum + (sum0 + sum1)

    @cute.jit
    def _out_row(self, out, req, r):
        token = req * Int32(self.q_tokens) + r // HEADS
        head = r % HEADS
        return cute.make_tensor(
            out.iterator
            + cute.assume(
                token * Int32(HEADS * HEAD_DIM) + head * Int32(HEAD_DIM),
                divby=8,
            ),
            cute.make_layout((HEAD_DIM,)),
        )

    @cute.jit
    def _store_o_half(self, out, req, r, half: int, o_vals, inv_sum) -> None:
        out_row = self._out_row(out, req, r)
        cp = cute.make_copy_atom(CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        vec_f = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        vec_b = cute.make_rmem_tensor(cute.make_layout((8,)), BFloat16)
        for g in cutlass.range_constexpr(8):
            for e in cutlass.range_constexpr(0, 8, 2):
                idx = 8 * g + e
                vec_f[e], vec_f[e + 1] = cute.arch.mul_packed_f32x2(
                    (o_vals[idx], o_vals[idx + 1]), (inv_sum, inv_sum)
                )
            vec_b.store(vec_f.load().to(BFloat16))
            cute.copy(cp, vec_b, cute.local_tile(out_row, (8,), (8 * half + g,)))

    @cute.jit
    def _store_zero_row(self, out, req, r) -> None:
        out_row = self._out_row(out, req, r)
        cp = cute.make_copy_atom(CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        zeros = cute.make_rmem_tensor(cute.make_layout((8,)), BFloat16)
        zeros.fill(0.0)
        for g in cutlass.range_constexpr(16):
            cute.copy(cp, zeros, cute.local_tile(out_row, (8,), (g,)))


@cache
def compile_swa(window: int, page_slots: int, query_rows: int):
    assert_not_capturing("Ergo SWA attention")
    rows = cute.sym_int32()
    q_width = HEADS * HEAD_DIM
    slot_elems = 2 * HEAD_DIM
    kv = make_fake_tensor(
        BFloat16,
        (cute.sym_int32(), 1, page_slots, slot_elems),
        (
            cute.sym_int64(divisibility=CHUNK),
            page_slots * slot_elems,
            slot_elems,
            1,
        ),
        assumed_align=32,
    )
    return cute.compile(
        ErgoSwaKernel(window, page_slots, query_rows),
        make_fake_tensor(
            BFloat16,
            (rows, q_width),
            (cute.sym_int64(divisibility=CHUNK), 1),
            assumed_align=32,
        ),
        kv,
        make_fake_tensor(
            Int32,
            (cute.sym_int32(), cute.sym_int32()),
            (cute.sym_int64(), 1),
            assumed_align=4,
        ),
        make_fake_tensor(
            Int32, (cute.sym_int32(),), (cute.sym_int64(),), assumed_align=4
        ),
        make_fake_tensor(
            BFloat16,
            (rows, q_width),
            (cute.sym_int64(divisibility=8), 1),
            assumed_align=16,
        ),
        Float32(0.1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@cache
def compile_swa_tcgen05(window: int, page_slots: int, query_rows: int, two_cta: bool):
    assert_not_capturing("Ergo SWA tcgen05 attention")
    width = HEADS * HEAD_DIM
    tokens = cute.sym_int32()
    reqs = cute.sym_int32()
    token_stride = cute.sym_int64(divisibility=16)
    q = make_fake_tensor(BFloat16, (tokens, width), (token_stride, 1), assumed_align=32)
    out = make_fake_tensor(BFloat16, (tokens, width), (width, 1), assumed_align=16)
    row_elems = 2 * HEAD_DIM
    kv = make_fake_tensor(
        BFloat16,
        (cute.sym_int32(), 1, page_slots, row_elems),
        (
            cute.sym_int64(divisibility=page_slots * row_elems),
            page_slots * row_elems,
            row_elems,
            1,
        ),
        assumed_align=32,
    )
    ld_red = torch.cuda.get_device_capability() >= (10, 3)
    return cute.compile(
        ErgoSwaTcgen05Kernel(window, query_rows, page_slots, ld_red, two_cta),
        q,
        kv,
        make_fake_tensor(Int32, (reqs, cute.sym_int32()), (cute.sym_int64(), 1)),
        make_fake_tensor(Int32, (reqs,), (cute.sym_int64(),)),
        out,
        Float32(1.0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --ptxas-options=-O2",
    )


SPLIT_K_STAGES = 3
SPLIT_V_STAGES = 2
SPLIT_TILE_BYTES = 2 * ga.HALF_BYTES  # 128 keys x 128 BF16 dims x 2 B (32 KB)


def unsupported_split_cache(kv_cache: torch.Tensor, window: int | None) -> str | None:
    if (reason := unsupported_cache(kv_cache, window)) is not None:
        return reason
    if not ga.supported_page_slots(kv_cache.shape[2]):
        return f"page_slots={kv_cache.shape[2]} unsupported for split-KV SWA"
    return None


class ErgoSplitSwaKernel(ga._SplitKvAttnBase):
    """Persistent 1-CTA/SM split-KV tcgen05 BF16 sliding-window decode kernel."""

    # Draft V can exceed the FP16 maximum before the merge.
    partial_dtype = BFloat16

    def __init__(
        self,
        num_ctas: int,
        q_tokens: int,
        window: int,
        ld_red: bool,
        single_req: bool,
        page_slots: int = 64,
    ) -> None:
        assert window > 0
        super().__init__(
            num_ctas,
            q_tokens,
            ld_red,
            single_req,
            page_slots,
            window=window,
            k_stages=SPLIT_K_STAGES,
            v_stages=SPLIT_V_STAGES,
        )

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        kv: cute.Tensor,
        block_table: cute.Tensor,
        seq_lens: cute.Tensor,
        out: cute.Tensor,
        workspace: cute.Tensor,
        plan: cute.Tensor,
        scale_log2: Float32,
        stream: cuda.CUstream,
    ) -> None:
        assert q.shape[1] == HEADS * HEAD_DIM
        assert (
            kv.shape[1] == 1
            and kv.shape[2] == self.page_slots
            and kv.shape[3] == 2 * HEAD_DIM
        )
        page_rows = Int32(kv.layout.stride[0] // (2 * HEAD_DIM))
        tma_rows = (kv.shape[0] - Int32(1)) * page_rows + Int32(self.page_slots)
        kv_tmap = create_tensor_map_tiled(
            kv.iterator.toint(),
            BFloat16,
            [2 * HEAD_DIM, tma_rows],
            [2 * HEAD_DIM // 8],
            [64, self.page_slots],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        self.main_kernel(
            kv_tmap,
            page_rows,
            q,
            block_table,
            seq_lens,
            workspace,
            plan,
            scale_log2,
        ).launch(
            grid=(self.num_ctas, 1, 1),
            block=(TC_THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
        )
        grid = self.num_ctas
        if const_expr(not self.single_req):
            grid = ga.MERGE_UNITS * seq_lens.shape[0] + self.num_ctas - 1
        self.merge_kernel(seq_lens, out, workspace, plan, Float32(1.0)).launch(
            grid=(grid, 1, 1),
            block=(32 * ga.MERGE_WARPS, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def main_kernel(
        self,
        kv_tmap: cutlass.GridConstant[TensorMap],
        page_rows: Int32,
        q,
        block_table,
        seq_lens,
        workspace,
        plan,
        scale_log2: Float32,
    ) -> None:
        cta_idx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()

        if const_expr(self.single_req):
            total = ga._req_tiles(seq_lens[0], self.window, self.q_tokens)
            base, extra = total // Int32(self.num_ctas), total % Int32(self.num_ctas)
            req0, tile0 = Int32(0), cta_idx * base + cutlass.min(cta_idx, extra)
            num_tiles = base + Int32(cta_idx < extra)
        else:
            req0, tile0, num_tiles = (plan[cta_idx, k] for k in range(3))
        if num_tiles == Int32(0):
            nvvm.exit()

        alloc = cutlass.memory.SmemAllocator()
        tile_elems = ga.TILE * HEAD_DIM
        k_smem = alloc.allocate_tensor(
            BFloat16,
            cute.make_layout((tile_elems, self.k_stages)),
            byte_alignment=1024,
        )
        v_smem = alloc.allocate_tensor(
            BFloat16,
            cute.make_layout((tile_elems, self.v_stages)),
            byte_alignment=1024,
        )
        stage = alloc.allocate_tensor(
            Float32, cute.make_layout((ga.SLOT_F, self.q_rows)), byte_alignment=16
        )
        s_tmem_base = alloc.allocate_tensor(
            Int32, cute.make_layout(1), byte_alignment=8
        )
        k_full_mbar = alloc.allocate_array(Int64, self.k_stages, byte_alignment=8)
        k_empty_mbar = alloc.allocate_array(Int64, self.k_stages, byte_alignment=8)
        v_tma_mbar = alloc.allocate_array(Int64, 1, byte_alignment=8)
        v_full_mbar = alloc.allocate_array(Int64, self.v_stages, byte_alignment=8)
        v_empty_mbar = alloc.allocate_array(Int64, self.v_stages, byte_alignment=8)
        s_full_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        p_lo_full_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        p_hi_full_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        o_done_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        q_full_mbar = alloc.allocate_array(Int64, 1, byte_alignment=8)
        o_read_mbar = alloc.allocate_array(Int64, 1, byte_alignment=8)

        softmax_threads = self.softmax_warps * 32
        if warp == Int32(TC_IDLE_WARP):
            with cute.arch.elect_one():
                nvvm.prefetch(kv_tmap.get_ptr().ir_value(), tensormap=True)
        if warp == Int32(TC_TMA_V_WARP):
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(self.k_stages):
                    cute.arch.mbarrier_init(k_full_mbar + s, 1)
                    cute.arch.mbarrier_init(k_empty_mbar + s, 1)
                cute.arch.mbarrier_init(v_tma_mbar, 1)
                for s in cutlass.range_constexpr(self.v_stages):
                    cute.arch.mbarrier_init(v_full_mbar + s, 1)
                    cute.arch.mbarrier_init(v_empty_mbar + s, 1)
                for b in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(s_full_mbar + b, 1)
                    cute.arch.mbarrier_init(p_lo_full_mbar + b, softmax_threads)
                    cute.arch.mbarrier_init(p_hi_full_mbar + b, softmax_threads)
                    cute.arch.mbarrier_init(o_done_mbar + b, 1)
                cute.arch.mbarrier_init(q_full_mbar, softmax_threads)
                cute.arch.mbarrier_init(o_read_mbar, softmax_threads)
                cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        tmem_bar_threads = 32 * (self.softmax_warps + 1)
        walk = (seq_lens, num_tiles, req0, tile0)
        if warp == Int32(TC_TMA_K_WARP):
            self._tma_k_loop(
                k_smem,
                kv_tmap,
                page_rows,
                block_table,
                *walk,
                k_full_mbar,
                k_empty_mbar,
            )
        elif warp == Int32(TC_TMA_V_WARP):
            self._tma_v_loop(
                v_smem,
                kv_tmap,
                page_rows,
                block_table,
                *walk,
                lane,
                v_tma_mbar,
                v_full_mbar,
                v_empty_mbar,
            )
        elif warp == Int32(TC_MMA_WARP):
            cute.arch.griddepcontrol_wait()
            tcgen05.alloc(s_tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
            tcgen05.fence_before_thread_sync()
            cute.arch.barrier_arrive(
                barrier_id=ga.BAR_TMEM, number_of_threads=tmem_bar_threads
            )
            tbase = s_tmem_base[0]
            qk_mbars = (k_full_mbar, k_empty_mbar, s_full_mbar)
            pv_mbars = (
                v_full_mbar,
                v_empty_mbar,
                p_lo_full_mbar,
                p_hi_full_mbar,
                o_done_mbar,
            )
            seg = Int32(0)
            start = Int32(0)
            req, tile = req0, tile0
            while start < num_tiles:
                end = self._segment_end(start, tile, seq_lens[req], num_tiles)
                cute.arch.mbarrier_wait(q_full_mbar, seg & 1)
                tcgen05.fence_after_thread_sync()
                self._issue_qk(k_smem, tbase, start, *qk_mbars)
                for i in cutlass.range(start, end - 1, unroll=1):
                    self._issue_qk(k_smem, tbase, i + 1, *qk_mbars)
                    self._issue_pv(v_smem, tbase, i, i == start, *pv_mbars)
                last = end - 1
                self._issue_pv(v_smem, tbase, last, last == start, *pv_mbars)
                cute.arch.mbarrier_wait(o_read_mbar, seg & 1)
                seg += 1
                req = self._next_request(seq_lens, req, end, num_tiles)
                start, tile = end, Int32(0)
            tcgen05.fence_after_thread_sync()
            tcgen05.dealloc(tbase)
        elif warp < Int32(self.softmax_warps):
            cute.arch.griddepcontrol_wait()
            cute.arch.barrier(
                barrier_id=ga.BAR_TMEM, number_of_threads=tmem_bar_threads
            )
            tcgen05.fence_after_thread_sync()
            softmax_mbars = (
                q_full_mbar,
                s_full_mbar,
                p_lo_full_mbar,
                p_hi_full_mbar,
                o_done_mbar,
                o_read_mbar,
            )
            self._softmax(
                stage,
                workspace,
                s_tmem_base[0],
                q,
                warp,
                lane,
                (*walk, cta_idx),
                scale_log2,
                softmax_mbars,
            )

        cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _load_tile_tma(
        self,
        dst_base,
        tmap_addr,
        page_rows,
        block_table,
        req,
        abs_tile,
        last_page,
        mbar_addr,
        kv_col: int,
    ) -> None:
        for p in cutlass.range_constexpr(self.pages_per_tile):
            page_idx = abs_tile * Int32(self.pages_per_tile) + Int32(p)
            if const_expr(p > 0):
                page_idx = cutlass.min(page_idx, last_page)
            page = block_table[req, page_idx]
            row = page * page_rows
            row_off = Int32(p * self.page_slots * 128)
            tma_load_2d(dst_base + row_off, tmap_addr, Int32(kv_col), row, mbar_addr)
            tma_load_2d(
                dst_base + Int32(ga.HALF_BYTES) + row_off,
                tmap_addr,
                Int32(kv_col + 64),
                row,
                mbar_addr,
            )

    @cute.jit
    def _tma_k_loop(
        self,
        k_smem,
        kv_tmap,
        page_rows,
        block_table,
        seq_lens,
        num_tiles,
        req0,
        tile0,
        k_full_mbar,
        k_empty_mbar,
    ) -> None:
        tmap_addr = kv_tmap.get_ptr().toint()
        waited = Int32(0)
        r, rel_tile = req0, tile0
        start = Int32(0)
        while start < num_tiles:
            sl = seq_lens[r]
            first_tile = ga._first_tile(sl, self.window, self.q_tokens)
            end = self._segment_end(start, rel_tile, sl, num_tiles)
            last_page = (
                (sl - Int32(1)) // Int32(self.page_slots)
                if const_expr(self.pages_per_tile > 1)
                else Int32(0)
            )
            for i in cutlass.range(start, end, unroll=1):
                abs_tile = first_tile + rel_tile
                if waited == Int32(0) and (abs_tile + Int32(1)) * Int32(
                    ga.TILE
                ) > sl - Int32(self.q_tokens):
                    cute.arch.griddepcontrol_wait()
                    waited = Int32(1)
                s = i % self.k_stages
                if i >= self.k_stages:
                    cute.arch.mbarrier_wait(
                        k_empty_mbar + s, ((i // self.k_stages) - 1) & 1
                    )
                mbar = k_full_mbar + s
                dst_base = Int32(k_smem[None, s].iterator.toint())
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar, SPLIT_TILE_BYTES)
                    self._load_tile_tma(
                        dst_base,
                        tmap_addr,
                        page_rows,
                        block_table,
                        r,
                        abs_tile,
                        last_page,
                        mbar.toint(),
                        0,
                    )
                rel_tile += 1
            r = self._next_request(seq_lens, r, end, num_tiles)
            start, rel_tile = end, Int32(0)

    @cute.jit
    def _tma_v_loop(
        self,
        v_smem,
        kv_tmap,
        page_rows,
        block_table,
        seq_lens,
        num_tiles,
        req0,
        tile0,
        lane,
        v_tma_mbar,
        v_full_mbar,
        v_empty_mbar,
    ) -> None:
        tmap_addr = kv_tmap.get_ptr().toint()
        v_u32 = cute.make_tensor(
            cute.recast_ptr(v_smem.iterator, dtype=Uint32),
            cute.make_layout(
                (32, ga.TILE, 2, self.v_stages),
                stride=(1, 32, 32 * ga.TILE, 64 * ga.TILE),
            ),
        )
        waited = Int32(0)
        tail_phase = Int32(0)
        r, rel_tile = req0, tile0
        start = Int32(0)
        while start < num_tiles:
            sl = seq_lens[r]
            first_tile = ga._first_tile(sl, self.window, self.q_tokens)
            end = self._segment_end(start, rel_tile, sl, num_tiles)
            last_page = (
                (sl - Int32(1)) // Int32(self.page_slots)
                if const_expr(self.pages_per_tile > 1)
                else Int32(0)
            )
            for i in cutlass.range(start, end, unroll=1):
                abs_tile = first_tile + rel_tile
                if waited == Int32(0) and (abs_tile + Int32(1)) * Int32(
                    ga.TILE
                ) > sl - Int32(self.q_tokens):
                    cute.arch.griddepcontrol_wait()
                    waited = Int32(1)
                s = i % self.v_stages
                if i >= self.v_stages:
                    cute.arch.mbarrier_wait(
                        v_empty_mbar + s, ((i // self.v_stages) - 1) & 1
                    )
                dst_base = Int32(v_smem[None, s].iterator.toint())
                is_full = (abs_tile + Int32(1)) * Int32(ga.TILE) <= sl
                mbar = (v_full_mbar + s) if is_full else v_tma_mbar
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar, SPLIT_TILE_BYTES)
                    self._load_tile_tma(
                        dst_base,
                        tmap_addr,
                        page_rows,
                        block_table,
                        r,
                        abs_tile,
                        last_page,
                        mbar.toint(),
                        HEAD_DIM,
                    )
                if not is_full:
                    cute.arch.mbarrier_wait(v_tma_mbar, tail_phase)
                    tail_phase ^= Int32(1)
                    valid = sl - abs_tile * Int32(ga.TILE)
                    for k in cutlass.range(valid, ga.TILE, unroll=1):
                        v_u32[lane, k, 0, s] = Uint32(0)
                        v_u32[lane, k, 1, s] = Uint32(0)
                    cute.arch.sync_warp()
                    cute.arch.fence_view_async_shared()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(v_full_mbar + s)
                rel_tile += 1
            r = self._next_request(seq_lens, r, end, num_tiles)
            start, rel_tile = end, Int32(0)


@cache
def _compile_split_swa(
    q_tokens: int,
    window: int,
    single_req: bool,
    page_slots: int,
    num_ctas: int,
    device: int,
):
    assert_not_capturing("Ergo split-KV SWA attention")
    width = HEADS * HEAD_DIM
    reqs = 1 if single_req else cute.sym_int32()
    tokens = q_tokens if single_req else cute.sym_int32()
    token_stride = cute.sym_int64(divisibility=16)
    q = make_fake_tensor(BFloat16, (tokens, width), (token_stride, 1), assumed_align=32)
    out = make_fake_tensor(BFloat16, (tokens, width), (width, 1), assumed_align=32)
    row_elems = 2 * HEAD_DIM
    kv = make_fake_tensor(
        BFloat16,
        (cute.sym_int32(), 1, page_slots, row_elems),
        (
            cute.sym_int64(divisibility=page_slots * row_elems),
            page_slots * row_elems,
            row_elems,
            1,
        ),
        assumed_align=32,
    )
    ld_red = torch.cuda.get_device_capability() >= (10, 3)
    return cute.compile(
        ErgoSplitSwaKernel(
            num_ctas,
            q_tokens,
            window,
            ld_red,
            single_req,
            page_slots,
        ),
        q,
        kv,
        make_fake_tensor(Int32, (reqs, cute.sym_int32()), (cute.sym_int64(), 1)),
        make_fake_tensor(Int32, (reqs,), (cute.sym_int64(),)),
        out,
        make_fake_tensor(Uint8, (cute.sym_int32(),), (1,), assumed_align=16),
        make_fake_tensor(Int32, (cute.sym_int32(), ga.PLAN_COLS), (ga.PLAN_COLS, 1)),
        Float32(1.0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --ptxas-options=-O2",
    )


def compile_split_swa(
    q_tokens: int,
    window: int,
    single_req: bool,
    page_slots: int = 64,
    num_ctas: int | None = None,
):
    device = torch.accelerator.current_device_index()
    num_ctas = num_ctas or ga.default_num_ctas(device)
    if not single_req:
        ga._compile_plan(num_ctas, device, window=window, q_tokens=q_tokens)
    return _compile_split_swa(
        q_tokens, window, single_req, page_slots, num_ctas, device
    )


class SplitSwaAttentionJit(VllmJitKernel[tuple[int, int, bool, int]]):
    def get_warmup_keys(
        self, q_len: int, window: int, page_slots: int = 64
    ) -> list[tuple[int, int, bool, int]]:
        return [
            (q_len, window, True, page_slots),
            (q_len, window, False, page_slots),
        ]

    def compile(self, compile_key: tuple[int, int, bool, int]) -> None:
        compile_split_swa(*compile_key)


SPLIT_SWA_JIT = SplitSwaAttentionJit()


def ergo_split_swa(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    window: int,
    num_ctas: int | None = None,
    plan: torch.Tensor | None = None,
) -> torch.Tensor:
    """`ga.ergo_global_attn` for a BF16 cache and a sliding window; plan is
    `ga.ergo_global_attn_plan` with this window and q_tokens."""
    page_slots = kv_cache.shape[2]
    num_ctas = num_ctas or ga.default_num_ctas(q.device.index)
    reqs = seq_lens.shape[0]
    assert reqs >= 1 and q.shape[0] % reqs == 0
    q_tokens = q.shape[0] // reqs
    assert (plan is None) == (reqs == 1)
    assert plan is None or plan.shape == (ga.plan_rows(num_ctas, reqs), ga.PLAN_COLS)
    kernel = _compile_split_swa(
        q_tokens, window, reqs == 1, page_slots, num_ctas, q.device.index
    )
    slots = reqs + num_ctas - 1
    assert slots * q_tokens * HEADS * ga.SLOT_BYTES < 2**31
    workspace = q.new_empty(slots * q_tokens * HEADS * ga.SLOT_BYTES, dtype=torch.uint8)
    kernel(
        q,
        kv_cache,
        block_table,
        seq_lens,
        out,
        workspace,
        seq_lens.new_empty((1, ga.PLAN_COLS)) if plan is None else plan,
        float(scale * LOG2E),
    )
    return out


class SwaAttentionJit(VllmJitKernel[tuple[str, int, int, int, bool]]):
    def get_warmup_keys(
        self, window: int, q_len: int, page_slots: int
    ) -> list[tuple[str, int, int, int, bool]]:
        keys: list[tuple[str, int, int, int, bool]] = []
        if _cluster_supported(window, page_slots, q_len):
            keys.append(("cluster", window, page_slots, q_len, False))
        if 1 <= q_len <= MAX_QT:
            keys.append(("tcgen05", window, page_slots, q_len, False))
            keys.append(("tcgen05", window, page_slots, q_len, True))
        return keys

    def compile(self, compile_key: tuple[str, int, int, int, bool]) -> None:
        kind, window, page_slots, q_len, two_cta = compile_key
        if kind == "cluster":
            compile_swa(window, page_slots, q_len)
        else:
            compile_swa_tcgen05(window, page_slots, q_len, two_cta)


SWA_JIT = SwaAttentionJit()


def ergo_swa(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    window: int,
    query_rows: int,
) -> torch.Tensor:
    reqs, page_slots = seq_lens.shape[0], kv_cache.shape[2]
    use_tcgen05 = 1 <= query_rows <= MAX_QT and (
        reqs > CLUSTER_MAX_REQS
        or not _cluster_supported(window, page_slots, query_rows)
    )
    if use_tcgen05:
        two_cta = reqs > num_compute_units(q.device.index)
        fn = compile_swa_tcgen05(window, page_slots, query_rows, two_cta)
    else:
        fn = compile_swa(window, page_slots, query_rows)
    fn(q, kv_cache, block_table, seq_lens, out, float(scale * LOG2E))
    return out
