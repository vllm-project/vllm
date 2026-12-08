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
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, vector
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import T, dsl_user_op

from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.host import (
    assert_not_capturing,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (
    add_ftz_f32,
    cluster_arrive_relaxed_aligned,
    cluster_wait_aligned,
    ex2_approx_ftz,
    fence_mbarrier_init_cluster,
    fma_ftz_f32,
    load_global_nc_s32_or,
    load_global_nc_u32x4_address,
    load_shared_f32_address,
    load_shared_f32x2_address,
    load_shared_f32x4_address,
    map_shared_address_to_peer,
    max_ftz_f32,
    mbarrier_arrive_expect_tx_address,
    mbarrier_init_address,
    mbarrier_try_wait_phase0_cluster,
    mma_m16n8k16_bf16,
    movmatrix_trans_b16,
    mul_ftz_f32,
    pack_bf16x2_rn,
    rcp_approx_ftz,
    round_bf16,
    scale_or_neg_inf,
    store_async_cluster_f32x2,
    store_async_cluster_f32x4,
    store_global_u32_address,
    store_shared_f32_address,
    store_shared_f32x4_address,
    sub_ftz_f32,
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


def _page_ref(bt_row, index, predicate, other, shift: int):
    if shift == 0:
        return load_global_nc_s32_or(bt_row + Int64(index) * 4, predicate, other)
    entry = load_global_nc_s32_or(
        bt_row + Int64(index >> shift) * 4, predicate, Int32(0)
    )
    ref = (entry << shift) | (index & ((1 << shift) - 1))
    keep = Int32(predicate)
    return ref * keep + other * (1 - keep)


def _qf(qr, head_dim: int) -> list:
    frags = []
    for h in range(head_dim // 64):
        w0 = (*qr[4 * h], *qr[4 * h + 1])
        w1 = (*qr[4 * h + 2], *qr[4 * h + 3])
        frags.extend(
            (w0[2 * s], w1[2 * s], w0[2 * s + 1], w1[2 * s + 1]) for s in range(4)
        )
    return frags


def _store_qf(frag: cute.Tensor, qf, head_dim: int) -> None:
    for s in range(head_dim // 16):
        for i in range(4):
            frag[4 * s + i] = qf[s][i]


def _read_qf(frag: cute.Tensor, head_dim: int) -> list:
    return [tuple(frag[4 * s + i] for i in range(4)) for s in range(head_dim // 16)]


@dsl_user_op
def _load_global_u32x4_address(address: Int64, *, loc=None, ip=None) -> tuple:
    """Coherent 128-bit global load for producer-written Q and tail KV."""
    ptr = llvm.inttoptr(
        llvm.PointerType.get(1), Int64(address).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
    )
    vec = cute.arch.load(ptr, ir.VectorType.get([4], T.i32()), loc=loc, ip=ip)
    return tuple(
        Uint32(
            vector.extract(
                vec, dynamic_position=[], static_position=[i], loc=loc, ip=ip
            )
        )
        for i in range(4)
    )


def _load_rows(q_base, q_stride, token0, head0, token1, head1, t, head_dim: int):
    q0 = q_base + (Int64(token0) * q_stride + Int64(head0 * head_dim)) * 2
    q1 = q_base + (Int64(token1) * q_stride + Int64(head1 * head_dim)) * 2
    loaded = []
    for h in range(head_dim // 64):
        lane_dims = Int64(16 * t + 64 * h) * 2
        loaded.extend(
            (
                _load_global_u32x4_address(q0 + lane_dims),
                _load_global_u32x4_address(q0 + lane_dims + 16),
                _load_global_u32x4_address(q1 + lane_dims),
                _load_global_u32x4_address(q1 + lane_dims + 16),
            )
        )
    return loaded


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
                    words = (
                        _load_global_u32x4_address(slot + 16 * half)
                        if page_tok0 is not None
                        else load_global_nc_u32x4_address(slot + 16 * half)
                    )
                    for w in range(4):
                        val = words[w]
                        if value == 1 and page_tok0 is not None:
                            val = cutlass.select_(in_bounds != Int32(0), val, Uint32(0))
                        regs[32 * j + 16 * value + 8 * h + 4 * half + w] = val


def _kv_words_bf16(regs: cute.Tensor, j: int, value: bool, head_dim: int) -> list:
    v = int(value)
    words = []
    for h in range(head_dim // 64):
        words.extend(regs[32 * j + 16 * v + 8 * h + w] for w in range(8))
    return words


def _scores(kw, qf, head_dim: int) -> list:
    zero = (Float32(0.0),) * 4
    sa = zero
    sb = zero
    for h in range(head_dim // 64):
        sa = mma_m16n8k16_bf16(qf[4 * h], kw[8 * h], kw[8 * h + 1], sa, ordered=True)
        sa = mma_m16n8k16_bf16(
            qf[4 * h + 1], kw[8 * h + 2], kw[8 * h + 3], sa, ordered=True
        )
        sb = mma_m16n8k16_bf16(
            qf[4 * h + 2], kw[8 * h + 4], kw[8 * h + 5], sb, ordered=True
        )
        sb = mma_m16n8k16_bf16(
            qf[4 * h + 3], kw[8 * h + 6], kw[8 * h + 7], sb, ordered=True
        )
    return [add_ftz_f32(sa[e], sb[e]) for e in range(4)]


def _online_step(s0: list, s1: list, state, o: cute.Tensor, head_dim: int):
    m0, m1, l0, l1 = state
    mx0 = Float32(NEG_INF)
    mx1 = Float32(NEG_INF)
    for x0, x1 in zip(s0, s1):
        mx0 = max_ftz_f32(mx0, x0)
        mx1 = max_ftz_f32(mx1, x1)
    for offset in (1, 2):
        mx0 = max_ftz_f32(mx0, cute.arch.shuffle_sync_bfly(mx0, offset=offset))
        mx1 = max_ftz_f32(mx1, cute.arch.shuffle_sync_bfly(mx1, offset=offset))
    mn0 = max_ftz_f32(m0, mx0)
    mn1 = max_ftz_f32(m1, mx1)
    a0 = ex2_approx_ftz(sub_ftz_f32(m0, mn0))
    a1 = ex2_approx_ftz(sub_ftz_f32(m1, mn1))
    ps0 = Float32(0.0)
    ps1 = Float32(0.0)
    p0, p1 = [], []
    for x0, x1 in zip(s0, s1):
        p0.append(ex2_approx_ftz(sub_ftz_f32(x0, mn0)))
        p1.append(ex2_approx_ftz(sub_ftz_f32(x1, mn1)))
        ps0 = add_ftz_f32(ps0, p0[-1])
        ps1 = add_ftz_f32(ps1, p1[-1])
    l0 = fma_ftz_f32(l0, a0, ps0)
    l1 = fma_ftz_f32(l1, a1, ps1)
    for j in range(head_dim // 8):
        o[4 * j] = mul_ftz_f32(a0, o[4 * j])
        o[4 * j + 1] = mul_ftz_f32(a0, o[4 * j + 1])
        o[4 * j + 2] = mul_ftz_f32(a1, o[4 * j + 2])
        o[4 * j + 3] = mul_ftz_f32(a1, o[4 * j + 3])
    return p0, p1, (mn0, mn1, l0, l1)


def _pv(o: cute.Tensor, p0: list, p1: list, vlo, vhi, head_dim: int) -> None:
    pa = (
        pack_bf16x2_rn(p0[0], p0[1]),
        pack_bf16x2_rn(p1[0], p1[1]),
        pack_bf16x2_rn(p0[2], p0[3]),
        pack_bf16x2_rn(p1[2], p1[3]),
    )
    for j in range(head_dim // 8):
        acc = mma_m16n8k16_bf16(
            pa,
            movmatrix_trans_b16(vlo[j]),
            movmatrix_trans_b16(vhi[j]),
            tuple(o[4 * j + i] for i in range(4)),
            ordered=True,
        )
        for i in range(4):
            o[4 * j + i] = acc[i]


def _attend_page_bf16(
    cur, qf, pos, lim0, lim1, low0, low1, sl2, state, o, head_dim: int
):
    s0, s1 = [], []
    for j in range(2):
        s = _scores(_kv_words_bf16(cur, j, False, head_dim), qf, head_dim)
        for e in range(2):
            key = pos + 8 * j + e
            s0.append(scale_or_neg_inf(s[e], sl2, key, lim0, low0))
            s1.append(scale_or_neg_inf(s[2 + e], sl2, key, lim1, low1))
    p0, p1, state = _online_step(s0, s1, state, o, head_dim)
    _pv(
        o,
        p0,
        p1,
        _kv_words_bf16(cur, 0, True, head_dim),
        _kv_words_bf16(cur, 1, True, head_dim),
        head_dim,
    )
    return state


def _stash_partial(so, sm, sl, g, t, o, m0, m1, l0, l1, head_dim: int) -> None:
    slot_bytes = 4 * (head_dim + 4)
    for offset in (1, 2):
        l0 = add_ftz_f32(l0, cute.arch.shuffle_sync_bfly(l0, offset=offset))
        l1 = add_ftz_f32(l1, cute.arch.shuffle_sync_bfly(l1, offset=offset))
    for h in range(head_dim // 64):
        r0 = so + g * slot_bytes + 64 * (t + 4 * h)
        r1 = r0 + 8 * slot_bytes
        for q in range(4):
            base = 32 * h + 8 * q
            store_shared_f32x4_address(
                r0 + 16 * q, (o[base], o[base + 1], o[base + 4], o[base + 5])
            )
            store_shared_f32x4_address(
                r1 + 16 * q, (o[base + 2], o[base + 3], o[base + 6], o[base + 7])
            )
    first = Int32(t == 0)
    store_shared_f32_address(sm + 4 * g, m0, first)
    store_shared_f32_address(sl + 4 * g, l0, first)
    store_shared_f32_address(sm + 4 * (g + 8), m1, first)
    store_shared_f32_address(sl + 4 * (g + 8), l1, first)


def _merge_warps_and_push_body(
    smem, mbar, tid, rank, head_dim: int, rows: int, cluster: int
) -> None:
    slot_bytes = 4 * (head_dim + 4)
    row = tid >> 3
    i8 = tid & 7
    s_m = WARPS * rows * slot_bytes
    s_l = s_m + WARPS * rows * 4
    s_recv = s_l + WARPS * rows * 4
    ms = [
        load_shared_f32_address(smem + s_m + 4 * (w * rows + row)) for w in range(WARPS)
    ]
    m = Float32(NEG_BIG)
    for w in range(WARPS):
        m = max_ftz_f32(m, ms[w])
    ls = Float32(0.0)
    chunks = head_dim // 32
    values = [[Float32(0.0)] * 4 for _ in range(chunks)]
    for w in range(WARPS):
        sc = ex2_approx_ftz(sub_ftz_f32(ms[w], m))
        ls = fma_ftz_f32(sc, load_shared_f32_address(smem + s_l + 64 * w + 4 * row), ls)
        src = smem + w * rows * slot_bytes + row * slot_bytes + 16 * i8
        for chunk in range(chunks):
            a = load_shared_f32x4_address(src + 128 * chunk)
            values[chunk] = [fma_ftz_f32(sc, a[i], values[chunk][i]) for i in range(4)]
    peer = row & (cluster - 1)
    sub_r = row >> 3
    dst = map_shared_address_to_peer(
        smem + s_recv + (sub_r * cluster + rank) * slot_bytes + 16 * i8, peer
    )
    remote_bar = map_shared_address_to_peer(mbar, peer)
    for chunk in range(chunks):
        store_async_cluster_f32x4(dst + 128 * chunk, values[chunk], remote_bar)
    store_async_cluster_f32x2(
        dst + 4 * head_dim, m, ls, remote_bar, Int32(i8 == 0), clobber_memory=True
    )


@cute.jit
def _wait_phase0(mbar: Int32) -> None:
    done = Int32(0)
    while done == Int32(0):
        done = mbarrier_try_wait_phase0_cluster(mbar)


@cute.jit
def _merge_cluster_8(recv: Int32, n_active: Int32, lane: Int32, head_dim: int):
    slot_bytes = 4 * (head_dim + 4)
    m = Float32(NEG_BIG)
    for k in range(n_active):
        m = max_ftz_f32(
            m, load_shared_f32_address(recv + k * slot_bytes + 4 * head_dim)
        )
    ls = Float32(0.0)
    ox = Float32(0.0)
    oy = Float32(0.0)
    hx = Float32(0.0)
    hy = Float32(0.0)
    for k in range(n_active):
        row = recv + k * slot_bytes
        mk = load_shared_f32_address(row + 4 * head_dim)
        sc = ex2_approx_ftz(sub_ftz_f32(mk, m))
        ls = fma_ftz_f32(sc, load_shared_f32_address(row + 4 * head_dim + 4), ls)
        lo = load_shared_f32x2_address(row + 8 * lane)
        hi = load_shared_f32x2_address(row + 256 + 8 * lane)
        ox = fma_ftz_f32(sc, lo[0], ox)
        oy = fma_ftz_f32(sc, lo[1], oy)
        hx = fma_ftz_f32(sc, hi[0], hx)
        hy = fma_ftz_f32(sc, hi[1], hy)
    return ls, ox, oy, hx, hy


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
        s_m = WARPS * self.rows * self.slot_bytes
        s_l = s_m + WARPS * self.rows * 4
        s_recv = s_l + WARPS * self.rows * 4
        self.smem_bytes = s_recv + self.rows * self.slot_bytes + 16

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
            smem=self.smem_bytes,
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

        smem = cute.arch.alloc_smem(Uint8, self.smem_bytes, alignment=128).toint()
        s_m = WARPS * self.rows * self.slot_bytes
        s_l = s_m + WARPS * self.rows * 4
        s_recv = s_l + WARPS * self.rows * 4
        mbar = smem + s_recv + self.rows * self.slot_bytes
        if tid == Int32(0):
            mbarrier_init_address(mbar, Int32(1), clobber_memory=True)
            fence_mbarrier_init_cluster()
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

        n_active = cutlass.min(
            Int32(self.cluster),
            Int32(Uint32(num_pages + WARPS - 1) // Uint32(WARPS)),
        )
        if tid == Int32(0):
            mbarrier_arrive_expect_tx_address(
                mbar,
                n_active * (self.rows_per_rank * self.push_bytes),
                clobber_memory=True,
            )

        entry = _page_ref(bt_row, pg, Int32(has_page), Int32(0), self.shift)
        cur = cute.make_rmem_tensor(cute.make_layout((64,)), Uint32)

        # Preload all past-token KV pages directly into registers before gdc_wait
        if has_page and (pg < tail_page):
            _load_page_bf16(
                cur, kv, kv_page_stride, entry, g, t, self.shift, self.head_dim
            )

        cute.arch.griddepcontrol_wait()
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
        qf_frag = cute.make_rmem_tensor(cute.make_layout((self.head_dim // 4,)), Uint32)
        _store_qf(
            qf_frag,
            _qf(
                _load_rows(
                    q, q_stride, token0, r0 & 7, token1, r1 & 7, t, self.head_dim
                ),
                self.head_dim,
            ),
            self.head_dim,
        )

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
            m0, m1, l0, l1 = _attend_page_bf16(
                cur,
                _read_qf(qf_frag, self.head_dim),
                pg * SUBPAGE + 2 * t,
                lim0,
                lim1,
                low0,
                low1,
                scale_log2,
                (m0, m1, l0, l1),
                o,
                self.head_dim,
            )

        if rank < n_active:
            _stash_partial(
                smem + warp * self.rows * self.slot_bytes,
                smem + s_m + 64 * warp,
                smem + s_l + 64 * warp,
                g,
                t,
                o,
                m0,
                m1,
                l0,
                l1,
                self.head_dim,
            )
            cute.arch.barrier()
            cluster_wait_aligned()
            if tid < Int32(self.rows * 8):
                _merge_warps_and_push_body(
                    smem, mbar, tid, rank, self.head_dim, self.rows, self.cluster
                )
        else:
            cluster_wait_aligned()

        # Parallel row merge: warps 0..1 each merge one row owned by this rank
        if warp < Int32(self.rows_per_rank):
            _wait_phase0(mbar)
            recv = smem + s_recv + warp * self.cluster * self.slot_bytes
            ls, ox, oy, hx, hy = _merge_cluster_8(recv, n_active, lane, self.head_dim)
            owned = rg * self.rows + warp * self.cluster + rank
            out_token = Int64(b * self.padded + (owned >> 3))
            out_row = (
                out + (out_token * out_stride + Int64(self.head_dim * (owned & 7))) * 2
            )
            inv = rcp_approx_ftz(ls)
            ox = round_bf16(mul_ftz_f32(ox, inv))
            oy = round_bf16(mul_ftz_f32(inv, oy))
            hx = round_bf16(mul_ftz_f32(hx, inv))
            hy = round_bf16(mul_ftz_f32(inv, hy))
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
