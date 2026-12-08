# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo sliding-window verify-decode attention (SM100/103, BF16 KV HND).

Cluster-split register-resident m16n8k16 attention (1 sub-page/warp, M=1..16).
Preloads past KV pages before griddepcontrol.wait() and launches wo early via PDL.
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Uint32
from cutlass.cute.nvgpu import CacheEvictionPriority, CopyG2ROp
from cutlass.cute.nvgpu.warp import LdMatrix8x8x16bOp, StMatrix8x8x16bOp
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.host import (
    assert_not_capturing,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (
    mma_m16n8k16_bf16,
)

SUBPAGE = 16  # MMA N-tile sub-page size
WARPS = 5
CHUNK = 16  # BF16 elements per thread per load: 32 B
LOG2E = 1.4426950408889634
NEG_BIG = -1e30
NEG_INF = float("-inf")


def padded_tokens(query_rows: int) -> int:
    return query_rows + (query_rows & 1)


def query_groups(query_rows: int) -> int:
    return padded_tokens(query_rows) // 2


def unsupported(
    kv_cache: torch.Tensor, window: int | None, query_rows: int
) -> str | None:
    if window is None or window <= 0:
        return "not a sliding-window layer"
    if not 1 <= query_rows <= 16:
        return f"query_rows={query_rows} outside 1..16"
    if kv_cache.dim() != 4 or kv_cache.dtype != torch.bfloat16:
        return f"kv_cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    _, hkv, page_slots, row = kv_cache.shape
    head_dim = row // 2
    stride = kv_cache.stride()
    max_subpages = (window + query_rows + SUBPAGE - 1) // SUBPAGE + 1
    if max_subpages > 8 * WARPS:
        return f"window={window} needs {max_subpages} subpages > {8 * WARPS}"
    if not (
        hkv == 1
        and row == 2 * head_dim
        and head_dim > 0
        and head_dim % 64 == 0
        and page_slots >= SUBPAGE
        and (page_slots & (page_slots - 1)) == 0
        and stride[1:] == (page_slots * row, row, 1)
        and stride[0] % CHUNK == 0
        and kv_cache.data_ptr() % 32 == 0
    ):
        return f"kv_cache layout {tuple(kv_cache.shape)} {stride}"
    return None


class ErgoSwaKernel:
    def __init__(
        self,
        window: int,
        page_slots: int,
        query_rows: int,
        head_dim: int = 128,
        heads: int = 8,
    ) -> None:
        assert page_slots >= SUBPAGE and (page_slots & (page_slots - 1)) == 0
        self.window = window
        self.page_slots = page_slots
        self.query_rows = query_rows
        self.padded = padded_tokens(query_rows)
        self.head_dim = head_dim
        self.halves = head_dim // 64  # 64-dim halves of a head row
        self.heads = heads
        self.rows = 2 * heads
        self.cluster = heads
        self.rows_per_rank = self.rows // self.cluster
        self.slot = head_dim + 4  # FP32 partial row, padded against bank conflicts
        self.push_bytes = 4 * (head_dim + 2)  # a pushed row: O, m and l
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
        num_reqs = q.shape[0] // self.padded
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
        warp = cute.arch.warp_idx()  # warp-uniform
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
        # Per warp: its V fragments (one 8x8 BF16 matrix per word, 16 * d
        # elements) for the stmatrix/ldmatrix.trans transpose.
        s_v = alloc.allocate_tensor(
            BFloat16,
            cute.make_ordered_layout((WARPS, 16 * d), order=(1, 0)),
            byte_alignment=128,
        )
        mbar_ptr = alloc.allocate_array(cutlass.Int64, 1, byte_alignment=8)
        if tid == 0:
            cute.arch.mbarrier_init(mbar_ptr, 1)
            cute.arch.mbarrier_init_fence()
        # Pairs with the cluster wait before the pushes: a peer pushes into
        # this CTA only once its mbarrier is initialized.
        cute.arch.cluster_arrive_relaxed(aligned=True)

        # Step metadata: no kernel in flight writes it, so it is safe to read
        # before griddepcontrol.wait().
        seq_len = seq_lens[b]
        last = (seq_len + SUBPAGE - 1) // SUBPAGE
        first_page = (
            cutlass.max(Int32(0), seq_len - self.query_rows - self.window + 1)
            // SUBPAGE
        )
        tail_page = cutlass.max(Int32(0), seq_len - self.query_rows) // SUBPAGE
        num_pages = cutlass.max(Int32(0), last - first_page)
        gw = rank * WARPS + warp
        pg = first_page + gw  # this warp's sub-page
        has_page = gw < num_pages

        # Ranks with at least one page (WARPS sub-pages per rank).
        n_active = cutlass.min(Int32(self.cluster), (num_pages + WARPS - 1) // WARPS)
        # Each active rank pushes rows_per_rank rows here. A peer's bytes may
        # land before this expect_tx; the phase still cannot complete before
        # this (its only) arrive.
        if tid == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(
                mbar_ptr, n_active * (self.rows_per_rank * self.push_bytes)
            )

        # This warp's sub-page: [SUBPAGE tokens][K | V].
        subs = self.page_slots // SUBPAGE
        entry = Int32(0)
        if has_page:
            entry = bt[b, pg // subs]
        kv_sub = cute.local_tile(
            kv[entry, 0, None, None], (SUBPAGE, 2 * d), (pg % subs, 0)
        )

        # Thread (g, t) loads tokens g and g + 8 of the sub-page, dims
        # [16 t, 16 t + 16) of each 64-dim half, of K and V, as 32 B chunks:
        # kv_frag[element, half, K/V, token row].
        kv_frag = cute.make_rmem_tensor(
            cute.make_layout((CHUNK, halves, 2, 2)), BFloat16
        )
        # [element, t, half, K/V, g, token row] -> [element, half, K/V, row]
        kv_src = cute.make_tensor(
            kv_sub.iterator,
            cute.make_layout(
                (CHUNK, 4, halves, 2, 8, 2),
                stride=(1, CHUNK, 64, d, 2 * d, 16 * d),
            ),
        )[None, t, None, None, g, None]
        # Every KV and Q byte is read once: skip L1.
        g2r = cute.make_copy_atom(
            CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=256,
            l1c_evict_priority=CacheEvictionPriority.NO_ALLOCATE,
        )

        if has_page and pg < tail_page:
            cute.copy(g2r, kv_src, kv_frag)

        cute.arch.griddepcontrol_wait()
        # wo may launch now; it waits (PDL) before reading our output.
        cute.arch.griddepcontrol_launch_dependents()

        # The tail sub-pages, which the producer has just written.
        if has_page and pg >= tail_page:
            cute.copy(g2r, kv_src, kv_frag)
            # V beyond seq_len is unwritten (may hold NaN): zero it.
            for j in cutlass.range_constexpr(2):
                if pg * SUBPAGE + 8 * j + g >= seq_len:
                    kv_frag[None, None, 1, j].fill(0.0)

        # Q rows g and g + 8 of this CTA's 16 (token, head) rows: the same
        # head, consecutive tokens, the same dims as K.
        # q_frag[element, half, row].
        rows = [rg * self.rows + g, rg * self.rows + g + 8]
        q_frag = cute.make_rmem_tensor(cute.make_layout((CHUNK, halves, 2)), BFloat16)
        # [element, t, half, head, token] -> [element, half, token]; this
        # CTA's two tokens are b * padded + 2 rg and the next.
        q_src = cute.make_tensor(
            q.iterator,
            cute.make_layout(
                (CHUNK, 4, halves, self.heads, q.shape[0]),
                stride=(1, CHUNK, 64, d, q.stride[0]),
            ),
        )[None, t, None, g, None]
        cute.copy(
            g2r,
            cute.local_tile(q_src, (CHUNK, halves, 2), (0, 0, b * self.groups + rg)),
            q_frag,
        )

        lims = [
            cutlass.min(seq_len - 1, seq_len - self.query_rows + rows[i] // 8)
            for i in range(2)
        ]
        lows = [lims[i] - self.window + 1 for i in range(2)]

        # O accumulator in m16n8 C-fragment order: o[col, row, n-tile] with
        # n-tile = 8 dims; flat index 4 * n-tile + 2 * row + col.
        o = cute.make_rmem_tensor(cute.make_layout((2, 2, d // 8)), Float32)
        o.fill(0.0)
        row_max = [Float32(NEG_BIG), Float32(NEG_BIG)]
        row_sum = [Float32(0.0), Float32(0.0)]

        if has_page:
            qw = cute.recast_tensor(q_frag, Uint32)  # [word, half, row]
            kvw = cute.recast_tensor(kv_frag, Uint32)  # [word, half, K/V, token row]

            # S = Q K^T: thread holds keys 2 t, 2 t + 1 (+ 8 j) of rows g, g + 8.
            s = [[], []]
            for j in cutlass.range_constexpr(2):
                qk = [(Float32(0.0),) * 4, (Float32(0.0),) * 4]
                for h in cutlass.range_constexpr(halves):
                    for k in cutlass.range_constexpr(4):
                        a = (
                            qw[2 * k, h, 0],
                            qw[2 * k, h, 1],
                            qw[2 * k + 1, h, 0],
                            qw[2 * k + 1, h, 1],
                        )
                        qk[k // 2] = mma_m16n8k16_bf16(
                            a,
                            kvw[2 * k, h, 0, j],
                            kvw[2 * k + 1, h, 0, j],
                            qk[k // 2],
                            ordered=True,
                        )
                for e in cutlass.range_constexpr(2):
                    key = pg * SUBPAGE + 2 * t + 8 * j + e
                    for i in cutlass.range_constexpr(2):
                        ok = (key <= lims[i]) & (key >= lows[i])
                        sc = qk[0][2 * i + e] + qk[1][2 * i + e]
                        s[i].append(cutlass.select_(ok, sc * scale_log2, NEG_INF))

            # Softmax over this sub-page. A warp sees one sub-page, so there is
            # no running max to rescale by: O starts at zero and the warps'
            # partials are merged below. NEG_BIG keeps a fully masked row's
            # exponents finite. p[col, row, k-half] is the A fragment of P V.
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
            p_bf16 = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
            p_bf16.store(p.load().to(BFloat16))
            pw = cute.recast_tensor(p_bf16, Uint32)

            # V is token-major in registers; the B fragment of P V wants it
            # dim-major. Transpose its 8x8 matrices through smem: stmatrix x4
            # then ldmatrix.trans x4 at the same per-lane row addresses.
            stsm = cute.make_copy_atom(StMatrix8x8x16bOp(num_matrices=4), BFloat16)
            ldsm = cute.make_copy_atom(
                LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16
            )
            v_frag = kv_frag[None, None, 1, None]  # [element, half, token row]
            vt_frag = cute.make_rmem_tensor(
                cute.make_layout((CHUNK, halves, 2)), BFloat16
            )
            v_flat = cute.flat_divide(v_frag, (8,))  # [8 elements, 2, half, row]
            vt_flat = cute.flat_divide(vt_frag, (8,))
            # Lane L addresses row L % 8 of matrix L // 8 of each group of 4.
            # lane_rows[element, group]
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
            vtw = cute.recast_tensor(vt_frag, Uint32)  # [word, half, token row]

            # O += P V, one n8 tile (8 dims) at a time.
            a = (pw[0], pw[1], pw[2], pw[3])
            for n in cutlass.range_constexpr(d // 8):
                w, h = n % 8, n // 8
                pv = mma_m16n8k16_bf16(
                    a,
                    vtw[w, h, 0],
                    vtw[w, h, 1],
                    tuple(o[i] for i in range(4 * n, 4 * n + 4)),
                    ordered=True,
                )
                for i in cutlass.range_constexpr(4):
                    o[4 * n + i] = pv[i]

        if rank < n_active:
            # Stash this warp's partial (O, m, l) for rows g and g + 8.
            for offset in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(2):
                    row_sum[i] = row_sum[i] + cute.arch.shuffle_sync_bfly(
                        row_sum[i], offset=1 << offset
                    )
            # o[col, row, (n-tile pair, quad, half)] -> row slot dims
            # 64 h + 16 t + 4 quad + 2 pair + col.
            o5 = cute.make_tensor(o.iterator, cute.make_layout((2, 2, 2, 4, halves)))
            for i in cutlass.range_constexpr(2):
                # [col, pair, quad, t, half] -> [col, pair, quad, half]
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

            # Merge the warps' partials: 8 threads per row, 4 dims per thread
            # per 32-dim chunk, then push the row to the rank that owns it.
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
        else:  # no pages for this rank: it only receives and merges
            cute.arch.cluster_wait()

        # Warps 0 .. rows_per_rank - 1 each merge one row this rank owns over
        # the active ranks: lane covers dims 2 lane, 2 lane + 1 of each half.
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
            token = b * self.padded + owned // 8
            out_row = cute.make_tensor(
                out[token, None].iterator,
                cute.make_layout((2, 32, 2, self.heads), stride=(1, 2, 64, d)),
            )[None, lane, None, owned % 8]
            out_row.store((row_acc.load() * cute.arch.rcp_approx(ls)).to(BFloat16))


@cache
def compile_swa(
    window: int, page_slots: int, query_rows: int, head_dim: int = 128, heads: int = 8
):
    assert_not_capturing("Ergo SWA attention")
    rows = cute.sym_int32()
    q_width = heads * head_dim
    slot_elems = 2 * head_dim
    kv = make_fake_tensor(
        BFloat16,
        (cute.sym_int32(), 1, page_slots, slot_elems),
        (cute.sym_int64(divisibility=CHUNK), cute.sym_int64(), slot_elems, 1),
        assumed_align=32,
    )
    return cute.compile(
        ErgoSwaKernel(window, page_slots, query_rows, head_dim, heads),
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


def prepare(
    window: int, page_slots: int, query_rows: int, head_dim: int = 128, heads: int = 8
) -> None:
    compile_swa(window, page_slots, query_rows, head_dim, heads)


def ergo_swa(
    q_pad: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out_pad: torch.Tensor,
    scale: float,
    window: int,
    query_rows: int,
) -> torch.Tensor:
    head_dim = kv_cache.shape[3] // 2
    heads = q_pad.shape[1] // head_dim
    compile_swa(window, kv_cache.shape[2], query_rows, head_dim, heads)(
        q_pad,
        kv_cache,
        block_table,
        seq_lens,
        out_pad,
        float(scale * LOG2E),
    )
    return out_pad[:query_rows]
