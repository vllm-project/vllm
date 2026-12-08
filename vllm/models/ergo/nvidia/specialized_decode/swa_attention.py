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
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

from vllm.cute_utils.ptx_mem import ld_global_v4
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.host import (
    assert_not_capturing,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (
    cluster_arrive_relaxed_aligned,
    cluster_wait_aligned,
    load_global_nc_s32_or,
    load_shared_f32_address,
    load_shared_f32x2_address,
    load_shared_f32x4_address,
    map_shared_address_to_peer,
    mma_m16n8k16_bf16,
    movmatrix_trans_b16,
    pack_bf16x2_rn,
    store_async_cluster_f32x2,
    store_async_cluster_f32x4,
    store_global_u32_address,
    store_shared_f32x4_address,
)

SUBPAGE = 16  # MMA N-tile sub-page size
WARPS = 5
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
        and stride[0] * 2 % 16 == 0
        and kv_cache.data_ptr() % 16 == 0
    ):
        return f"kv_cache layout {tuple(kv_cache.shape)} {stride}"
    return None


def _load_page_bf16(
    regs: cute.Tensor,
    kv_base,
    page_stride,
    ref,
    g,
    t,
    shift: int,
    head_dim: int,
    page_tok0=None,
    seq_len=None,
) -> None:
    slot_elems = 2 * head_dim
    entry = ref if shift == 0 else (ref >> shift)
    sub = None if shift == 0 else (ref & ((1 << shift) - 1))
    sub_bytes = Int64(0) if sub is None else Int64(sub) * (SUBPAGE * slot_elems * 2)
    base = kv_base + Int64(entry) * page_stride * 2 + sub_bytes
    for j in range(2):
        in_bounds = (
            Int32(1) if page_tok0 is None else Int32((page_tok0 + 8 * j + g) < seq_len)
        )
        for value in range(2):
            for h in range(head_dim // 64):
                element = (8 * j + g) * slot_elems + value * head_dim + 64 * h + 16 * t
                slot = base + Int64(element) * 2
                for half in range(2):
                    words = ld_global_v4(slot + 16 * half, nc=(page_tok0 is None))
                    for w in range(4):
                        val = words[w]
                        if value == 1 and page_tok0 is not None:
                            val = cutlass.select_(in_bounds != Int32(0), val, Uint32(0))
                        regs[32 * j + 16 * value + 8 * h + 4 * half + w] = val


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
        self.shift = (page_slots // SUBPAGE).bit_length() - 1
        self.query_rows = query_rows
        self.padded = padded_tokens(query_rows)
        self.head_dim = head_dim
        self.heads = heads
        self.rows = 2 * heads
        self.cluster = heads
        self.rows_per_rank = self.rows // self.cluster
        self.slot_bytes = 4 * (head_dim + 4)
        self.push_bytes = 4 * (head_dim + 2)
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
        num_reqs = Int32(q.shape[0] // self.padded)
        self.kernel(
            q.iterator.toint(),
            Int64(q.stride[0]),
            kv.iterator.toint(),
            Int64(kv.stride[0]),
            bt.iterator.toint(),
            Int64(bt.stride[0]),
            seq_lens.iterator.toint(),
            out.iterator.toint(),
            Int64(out.stride[0]),
            scale_log2,
        ).launch(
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
        q: Int64,
        q_stride: Int64,
        kv: Int64,
        kv_page_stride: Int64,
        bt: Int64,
        bt_stride: Int64,
        seq_lens: Int64,
        out: Int64,
        out_stride: Int64,
        scale_log2: Float32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        lane = tid & 31
        warp = tid >> 5
        rank = cute.arch.block_idx_in_cluster()
        c_idx = bx // self.cluster
        b = c_idx // self.groups
        rg = c_idx % self.groups
        g = lane >> 2
        t = lane & 3

        alloc = cutlass.memory.SmemAllocator()
        s_o_ptr = alloc.allocate(
            WARPS * self.rows * self.slot_bytes, byte_alignment=128
        )
        s_m = alloc.allocate_tensor(
            Float32,
            cute.make_layout((WARPS, self.rows), stride=(self.rows, 1)),
            byte_alignment=16,
        )
        s_l = alloc.allocate_tensor(
            Float32,
            cute.make_layout((WARPS, self.rows), stride=(self.rows, 1)),
            byte_alignment=16,
        )
        s_recv_ptr = alloc.allocate(self.rows * self.slot_bytes, byte_alignment=16)
        mbar_ptr = alloc.allocate_array(Int64, 1, byte_alignment=8)
        s_o = Int32(s_o_ptr.toint())
        s_recv = Int32(s_recv_ptr.toint())
        mbar = Int32(mbar_ptr.toint())
        if tid == Int32(0):
            cute.arch.mbarrier_init(mbar_ptr, 1)
            cute.arch.mbarrier_init_fence()
        # Pairs with the cluster wait before the pushes: a peer pushes into
        # this CTA only once its mbarrier is initialized.
        cluster_arrive_relaxed_aligned()

        # Static step metadata — safe before griddepcontrol.wait()
        seq_len = load_global_nc_s32_or(seq_lens + Int64(b) * 4, Int32(1), Int32(0))
        bt_row = bt + Int64(b) * bt_stride * 4
        last = (seq_len + SUBPAGE - 1) >> 4
        first_page = (
            cutlass.max(Int32(0), seq_len - self.query_rows - self.window + 1) >> 4
        )
        tail_page = cutlass.max(Int32(0), seq_len - self.query_rows) >> 4
        num_pages = cutlass.max(Int32(0), last - first_page)
        gw = rank * WARPS + warp
        pg = first_page + gw
        has_page = gw < num_pages

        # Ranks with at least one page (WARPS sub-pages per rank).
        n_active = cutlass.min(
            Int32(self.cluster),
            Int32(Uint32(num_pages + WARPS - 1) // Uint32(WARPS)),
        )
        # Each active rank pushes rows_per_rank rows here. A peer's bytes may
        # land before this expect_tx; the phase still cannot complete before
        # this (its only) arrive.
        if tid == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(
                mbar_ptr, n_active * (self.rows_per_rank * self.push_bytes)
            )

        if cutlass.const_expr(self.shift == 0):
            entry = load_global_nc_s32_or(
                bt_row + Int64(pg) * 4, Int32(has_page), Int32(0)
            )
        else:
            bt_entry = load_global_nc_s32_or(
                bt_row + Int64(pg >> self.shift) * 4, Int32(has_page), Int32(0)
            )
            ref = (bt_entry << self.shift) | (pg & ((1 << self.shift) - 1))
            entry = ref * Int32(has_page)

        cur = cute.make_rmem_tensor(cute.make_layout((64,)), Uint32)

        # Preload all past-token KV pages directly into registers before gdc_wait
        if has_page and (pg < tail_page):
            _load_page_bf16(
                cur, kv, kv_page_stride, entry, g, t, self.shift, self.head_dim
            )

        cute.arch.griddepcontrol_wait()
        # wo may launch now; it waits (PDL) before reading our output.
        cute.arch.griddepcontrol_launch_dependents()

        # Load tail page(s) written by qkv_front (zero V beyond seq_len)
        if has_page and (pg >= tail_page):
            _load_page_bf16(
                cur,
                kv,
                kv_page_stride,
                entry,
                g,
                t,
                self.shift,
                self.head_dim,
                pg * SUBPAGE,
                seq_len,
            )

        # Load Q rows (hot in L2 from qkv_front)
        r0 = rg * self.rows + g
        r1 = r0 + 8
        token0 = b * self.padded + (r0 >> 3)
        token1 = b * self.padded + (r1 >> 3)
        q0_ptr = q + (Int64(token0) * q_stride + Int64((r0 & 7) * self.head_dim)) * 2
        q1_ptr = q + (Int64(token1) * q_stride + Int64((r1 & 7) * self.head_dim)) * 2
        qf_frag = cute.make_rmem_tensor(cute.make_layout((self.head_dim // 4,)), Uint32)
        for h in cutlass.range_constexpr(self.head_dim // 64):
            lane_dims = Int64(16 * t + 64 * h) * 2
            w0 = (
                *ld_global_v4(q0_ptr + lane_dims),
                *ld_global_v4(q0_ptr + lane_dims + 16),
            )
            w1 = (
                *ld_global_v4(q1_ptr + lane_dims),
                *ld_global_v4(q1_ptr + lane_dims + 16),
            )
            for s in cutlass.range_constexpr(4):
                base = 4 * (4 * h + s)
                qf_frag[base] = w0[2 * s]
                qf_frag[base + 1] = w1[2 * s]
                qf_frag[base + 2] = w0[2 * s + 1]
                qf_frag[base + 3] = w1[2 * s + 1]

        lim0 = cutlass.min(seq_len - 1, seq_len - self.query_rows + (r0 >> 3))
        lim1 = cutlass.min(seq_len - 1, seq_len - self.query_rows + (r1 >> 3))
        low0 = lim0 - self.window + 1
        low1 = lim1 - self.window + 1

        o = cute.make_rmem_tensor(cute.make_layout((self.head_dim // 2,)), Float32)
        for i in cutlass.range_constexpr(self.head_dim // 2):
            o[i] = Float32(0.0)
        m0 = Float32(NEG_BIG)
        m1 = Float32(NEG_BIG)
        l0 = Float32(0.0)
        l1 = Float32(0.0)

        if has_page:
            qf = [
                tuple(qf_frag[4 * s + i] for i in range(4))
                for s in range(self.head_dim // 16)
            ]
            pos = pg * SUBPAGE + 2 * t
            s0, s1 = [], []
            for j in cutlass.range_constexpr(2):
                kw = [
                    cur[32 * j + 8 * h + w]
                    for h in range(self.head_dim // 64)
                    for w in range(8)
                ]
                sa = (Float32(0.0),) * 4
                sb = (Float32(0.0),) * 4
                for h in cutlass.range_constexpr(self.head_dim // 64):
                    sa = mma_m16n8k16_bf16(
                        qf[4 * h], kw[8 * h], kw[8 * h + 1], sa, ordered=True
                    )
                    sa = mma_m16n8k16_bf16(
                        qf[4 * h + 1], kw[8 * h + 2], kw[8 * h + 3], sa, ordered=True
                    )
                    sb = mma_m16n8k16_bf16(
                        qf[4 * h + 2], kw[8 * h + 4], kw[8 * h + 5], sb, ordered=True
                    )
                    sb = mma_m16n8k16_bf16(
                        qf[4 * h + 3], kw[8 * h + 6], kw[8 * h + 7], sb, ordered=True
                    )
                sc = [sa[e] + sb[e] for e in range(4)]
                for e in cutlass.range_constexpr(2):
                    key = pos + 8 * j + e
                    ok0 = (key <= lim0) & (key >= low0)
                    ok1 = (key <= lim1) & (key >= low1)
                    s0.append(cutlass.select_(ok0, sc[e] * scale_log2, NEG_INF))
                    s1.append(cutlass.select_(ok1, sc[2 + e] * scale_log2, NEG_INF))

            # Online softmax
            mx0 = Float32(NEG_INF)
            mx1 = Float32(NEG_INF)
            for idx in cutlass.range_constexpr(4):
                mx0 = cute.arch.fmax(mx0, s0[idx])
                mx1 = cute.arch.fmax(mx1, s1[idx])
            for offset in cutlass.range_constexpr(2):
                mx0 = cute.arch.fmax(
                    mx0, cute.arch.shuffle_sync_bfly(mx0, offset=1 << offset)
                )
                mx1 = cute.arch.fmax(
                    mx1, cute.arch.shuffle_sync_bfly(mx1, offset=1 << offset)
                )
            mn0 = cute.arch.fmax(m0, mx0)
            mn1 = cute.arch.fmax(m1, mx1)
            a0 = cute.math.exp2(m0 - mn0, fastmath=True)
            a1 = cute.math.exp2(m1 - mn1, fastmath=True)
            ps0 = Float32(0.0)
            ps1 = Float32(0.0)
            p0, p1 = [], []
            for idx in cutlass.range_constexpr(4):
                p0.append(cute.math.exp2(s0[idx] - mn0, fastmath=True))
                p1.append(cute.math.exp2(s1[idx] - mn1, fastmath=True))
                ps0 = ps0 + p0[-1]
                ps1 = ps1 + p1[-1]
            l0 = l0 * a0 + ps0
            l1 = l1 * a1 + ps1
            m0 = mn0
            m1 = mn1
            for j in cutlass.range_constexpr(self.head_dim // 8):
                o[4 * j] = a0 * o[4 * j]
                o[4 * j + 1] = a0 * o[4 * j + 1]
                o[4 * j + 2] = a1 * o[4 * j + 2]
                o[4 * j + 3] = a1 * o[4 * j + 3]

            # PV MMA
            pa = (
                pack_bf16x2_rn(p0[0], p0[1]),
                pack_bf16x2_rn(p1[0], p1[1]),
                pack_bf16x2_rn(p0[2], p0[3]),
                pack_bf16x2_rn(p1[2], p1[3]),
            )
            vlo = [
                cur[16 + 8 * h + w]
                for h in range(self.head_dim // 64)
                for w in range(8)
            ]
            vhi = [
                cur[48 + 8 * h + w]
                for h in range(self.head_dim // 64)
                for w in range(8)
            ]
            for j in cutlass.range_constexpr(self.head_dim // 8):
                acc = mma_m16n8k16_bf16(
                    pa,
                    movmatrix_trans_b16(vlo[j]),
                    movmatrix_trans_b16(vhi[j]),
                    tuple(o[4 * j + i] for i in range(4)),
                    ordered=True,
                )
                for i in cutlass.range_constexpr(4):
                    o[4 * j + i] = acc[i]

        if rank < n_active:
            # Stash warp partial to smem
            for offset in cutlass.range_constexpr(2):
                l0 = l0 + cute.arch.shuffle_sync_bfly(l0, offset=1 << offset)
                l1 = l1 + cute.arch.shuffle_sync_bfly(l1, offset=1 << offset)
            so_w = s_o + warp * self.rows * self.slot_bytes
            for h in cutlass.range_constexpr(self.head_dim // 64):
                r0_s = so_w + g * self.slot_bytes + 64 * (t + 4 * h)
                r1_s = r0_s + 8 * self.slot_bytes
                for q_i in cutlass.range_constexpr(4):
                    base = 32 * h + 8 * q_i
                    store_shared_f32x4_address(
                        r0_s + 16 * q_i,
                        (o[base], o[base + 1], o[base + 4], o[base + 5]),
                    )
                    store_shared_f32x4_address(
                        r1_s + 16 * q_i,
                        (o[base + 2], o[base + 3], o[base + 6], o[base + 7]),
                    )
            if t == Int32(0):
                s_m[warp, g] = m0
                s_l[warp, g] = l0
                s_m[warp, g + 8] = m1
                s_l[warp, g + 8] = l1

            cute.arch.barrier()
            cluster_wait_aligned()

            # Merge warps and push to peer rank owning each row
            if tid < Int32(self.rows * 8):
                row = tid >> 3
                i8 = tid & 7
                ms = [s_m[w, row] for w in range(WARPS)]
                m = Float32(NEG_BIG)
                for w in cutlass.range_constexpr(WARPS):
                    m = cute.arch.fmax(m, ms[w])
                ls = Float32(0.0)
                chunks = self.head_dim // 32
                values = [[Float32(0.0)] * 4 for _ in range(chunks)]
                for w in cutlass.range_constexpr(WARPS):
                    sc = cute.math.exp2(ms[w] - m, fastmath=True)
                    ls = sc * s_l[w, row] + ls
                    src = s_o + (w * self.rows + row) * self.slot_bytes + 16 * i8
                    for chunk in cutlass.range_constexpr(chunks):
                        a = load_shared_f32x4_address(src + 128 * chunk)
                        for i in cutlass.range_constexpr(4):
                            values[chunk][i] = sc * a[i] + values[chunk][i]
                peer = row & (self.cluster - 1)
                sub_r = row >> 3
                dst = map_shared_address_to_peer(
                    s_recv + (sub_r * self.cluster + rank) * self.slot_bytes + 16 * i8,
                    peer,
                )
                remote_bar = map_shared_address_to_peer(mbar, peer)
                for chunk in cutlass.range_constexpr(chunks):
                    store_async_cluster_f32x4(
                        dst + 128 * chunk, values[chunk], remote_bar
                    )
                store_async_cluster_f32x2(
                    dst + 4 * self.head_dim,
                    m,
                    ls,
                    remote_bar,
                    Int32(i8 == 0),
                    clobber_memory=True,
                )
        else:  # no pages for this rank: it only receives and merges
            cluster_wait_aligned()

        # Parallel row merge: warps 0..1 each merge one row owned by this rank
        if warp < Int32(self.rows_per_rank):
            cute.arch.mbarrier_wait(mbar_ptr, 0)
            recv = s_recv + warp * self.cluster * self.slot_bytes
            m = Float32(NEG_BIG)
            for k in range(n_active):
                m = cute.arch.fmax(
                    m,
                    load_shared_f32_address(
                        recv + k * self.slot_bytes + 4 * self.head_dim
                    ),
                )
            ls = Float32(0.0)
            ox = Float32(0.0)
            oy = Float32(0.0)
            hx = Float32(0.0)
            hy = Float32(0.0)
            for k in range(n_active):
                row_ptr = recv + k * self.slot_bytes
                mk = load_shared_f32_address(row_ptr + 4 * self.head_dim)
                sc = cute.math.exp2(mk - m, fastmath=True)
                ls = sc * load_shared_f32_address(row_ptr + 4 * self.head_dim + 4) + ls
                lo = load_shared_f32x2_address(row_ptr + 8 * lane)
                hi = load_shared_f32x2_address(row_ptr + 256 + 8 * lane)
                ox = sc * lo[0] + ox
                oy = sc * lo[1] + oy
                hx = sc * hi[0] + hx
                hy = sc * hi[1] + hy
            owned = rg * self.rows + warp * self.cluster + rank
            out_token = Int64(b * self.padded + (owned >> 3))
            out_row = (
                out + (out_token * out_stride + Int64(self.head_dim * (owned & 7))) * 2
            )
            inv = cute.arch.rcp_approx(ls)
            ox = ox * inv
            oy = inv * oy
            hx = hx * inv
            hy = inv * hy
            store_global_u32_address(out_row + 4 * Int64(lane), pack_bf16x2_rn(ox, oy))
            store_global_u32_address(
                out_row + 128 + 4 * Int64(lane), pack_bf16x2_rn(hx, hy)
            )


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
        (cute.sym_int64(divisibility=8), cute.sym_int64(), slot_elems, 1),
        assumed_align=16,
    )
    return cute.compile(
        ErgoSwaKernel(window, page_slots, query_rows, head_dim, heads),
        make_fake_tensor(
            BFloat16,
            (rows, q_width),
            (cute.sym_int64(divisibility=8), 1),
            assumed_align=16,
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
