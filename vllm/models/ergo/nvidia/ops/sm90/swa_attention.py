# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Env-gated SM90a sliding-window verify-decode attention (`ERGO_SM90_SWA_ATTN=1`).

Ports `vllm/models/ergo/nvidia/specialized_decode/swa_attention.py` to Hopper
SM90a with native support for BOTH FP8 E4M3 KV (`--kv-cache-dtype fp8`, zero
memory/dtype change!) and BF16 KV:
  - Replaces SM100-only 256-bit `CopyG2ROp` with SM90a-native 128-bit `CopyG2ROp`
    (1x 128-bit load per thread for FP8 KV, 2x 128-bit loads for BF16 Q/KV).
  - Adds exact SM90a register E4M3 -> BF16 widening (`cvt.rn.f16x2.e4m3x2` ->
    `cvt.f32.f16` -> `cvt.rn.bf16x2.f32`) with host-folded `k_scale` and
    epilogue `v_scale` (zero extra QK/PV instructions).
  - Normalizes TP=8 `hkv == 1` `stride[1]` via zero-copy `as_strided`.
  - Keeps 100% BF16 queries (`disable_flashinfer_q_quantization=true`),
    register-resident `mma.sync.m16n8k16`, SM90a `stmatrix`/`ldmatrix.trans`,
    SM90a `store_async_dsmem` cluster merge, and PDL overlap with `wo`.

Env knobs:
  ERGO_SM90_SWA_ATTN=1          enable on all 48 SWA layers (default 0)
  ERGO_SM90_SWA_QUERY_ROWS      comma-separated precompiled query_rows (default 1,7,8,9)
  ERGO_SM90_SWA_MAX_REQS        max decode requests per step (default 16)
"""

from __future__ import annotations

import os
from functools import cache
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import CacheEvictionPriority, CopyG2ROp
from cutlass.cute.nvgpu.warp import LdMatrix8x8x16bOp, StMatrix8x8x16bOp
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import T, dsl_user_op

from vllm.cute_utils import mma_sync
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.host import (
    assert_not_capturing,
)

logger = init_logger(__name__)

HEAD_DIM = 128
HEADS = 8
SUBPAGE = 16
WARPS = 5
CHUNK = 16
LOG2E = 1.4426950408889634
NEG_BIG = -1e30
NEG_INF = float("-inf")


@dsl_user_op
def _e4m3x4_to_bf16x4_sm90(word: Uint32, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    """Exact SM90a widening of four E4M3 bytes in `word` to two BF16x2 pairs:
    (bytes 0-1, bytes 2-3), lower byte in bits 0-15."""
    pair = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip)],
        "{\n\t"
        ".reg .b16 b01, b23, h0, h1, h2, h3;\n\t"
        ".reg .b32 f16_01, f16_23;\n\t"
        ".reg .f32 f0, f1, f2, f3;\n\t"
        "mov.b32 {b01, b23}, $2;\n\t"
        "cvt.rn.f16x2.e4m3x2 f16_01, b01;\n\t"
        "cvt.rn.f16x2.e4m3x2 f16_23, b23;\n\t"
        "mov.b32 {h0, h1}, f16_01;\n\t"
        "mov.b32 {h2, h3}, f16_23;\n\t"
        "cvt.f32.f16 f0, h0;\n\t"
        "cvt.f32.f16 f1, h1;\n\t"
        "cvt.f32.f16 f2, h2;\n\t"
        "cvt.f32.f16 f3, h3;\n\t"
        "cvt.rn.bf16x2.f32 $0, f1, f0;\n\t"
        "cvt.rn.bf16x2.f32 $1, f3, f2;\n\t"
        "}",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    lo = Uint32(llvm.extractvalue(T.i32(), pair, [0], loc=loc, ip=ip))
    hi = Uint32(llvm.extractvalue(T.i32(), pair, [1], loc=loc, ip=ip))
    return lo, hi


def _query_groups(query_rows: int) -> int:
    return (query_rows + 1) // 2


class Sm90ErgoSwaKernel:
    """SM90a port of ErgoSwaKernel supporting both FP8 E4M3 and BF16 HND KV."""

    def __init__(
        self, window: int, page_slots: int, query_rows: int, is_fp8: bool
    ) -> None:
        assert page_slots >= SUBPAGE and (page_slots & (page_slots - 1)) == 0
        self.window = window
        self.page_slots = page_slots
        self.query_rows = query_rows
        self.is_fp8 = is_fp8
        self.head_dim = HEAD_DIM
        self.halves = HEAD_DIM // 64
        self.heads = HEADS
        self.rows = 2 * HEADS
        self.cluster = HEADS
        self.rows_per_rank = self.rows // self.cluster
        self.slot = HEAD_DIM + 4
        self.push_bytes = 4 * (HEAD_DIM + 2)
        self.groups = _query_groups(query_rows)

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        kv: cute.Tensor,
        bt: cute.Tensor,
        seq_lens: cute.Tensor,
        out: cute.Tensor,
        scale_log2: Float32,
        v_scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        num_reqs = seq_lens.shape[0]
        self.kernel(q, kv, bt, seq_lens, out, scale_log2, v_scale).launch(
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
        v_scale: Float32,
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

        # SM90a max global load width is 128 bits (v4.b32).
        g2r_bf16 = cute.make_copy_atom(
            CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=128,
            l1c_evict_priority=CacheEvictionPriority.NO_ALLOCATE,
        )

        if cutlass.const_expr(self.is_fp8):
            kv_frag_fp8 = cute.make_rmem_tensor(
                cute.make_layout((CHUNK, halves, 2, 2)), Float8E4M3FN
            )
            g2r_fp8 = cute.make_copy_atom(
                CopyG2ROp(),
                Float8E4M3FN,
                num_bits_per_copy=128,
                l1c_evict_priority=CacheEvictionPriority.NO_ALLOCATE,
            )
            if has_page and pg < tail_page:
                cute.copy(g2r_fp8, kv_src, kv_frag_fp8)
        else:
            if has_page and pg < tail_page:
                cute.copy(g2r_bf16, kv_src, kv_frag)

        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        if cutlass.const_expr(self.is_fp8):
            if has_page and pg >= tail_page:
                cute.copy(g2r_fp8, kv_src, kv_frag_fp8)
            if has_page:
                kv_u32 = cute.recast_tensor(kv_frag_fp8, Uint32)
                bf_u32 = cute.recast_tensor(kv_frag, Uint32)
                for h in cutlass.range_constexpr(halves):
                    for kv_i in cutlass.range_constexpr(2):
                        for r in cutlass.range_constexpr(2):
                            for w in cutlass.range_constexpr(4):
                                lo, hi = _e4m3x4_to_bf16x4_sm90(kv_u32[w, h, kv_i, r])
                                bf_u32[2 * w, h, kv_i, r] = lo
                                bf_u32[2 * w + 1, h, kv_i, r] = hi
                if pg >= tail_page:
                    for j in cutlass.range_constexpr(2):
                        if pg * SUBPAGE + 8 * j + g >= seq_len:
                            kv_frag[None, None, 1, j].fill(0.0)
        else:
            if has_page and pg >= tail_page:
                cute.copy(g2r_bf16, kv_src, kv_frag)
                for j in cutlass.range_constexpr(2):
                    if pg * SUBPAGE + 8 * j + g >= seq_len:
                        kv_frag[None, None, 1, j].fill(0.0)

        rows = [rg * self.rows + g, rg * self.rows + g + 8]
        q_frag = cute.make_rmem_tensor(cute.make_layout((CHUNK, halves, 2)), BFloat16)
        token = b * self.query_rows + 2 * rg
        q_src = cute.make_tensor(
            q.iterator + token * q.stride[0],
            cute.make_layout(
                (CHUNK, 4, halves, self.heads, 2),
                stride=(1, CHUNK, 64, d, q.stride[0]),
            ),
        )[None, t, None, g, None]
        if 2 * rg + 1 < self.query_rows:
            cute.copy(g2r_bf16, q_src, q_frag)
        else:
            cute.copy(g2r_bf16, q_src[None, None, 0], q_frag[None, None, 0])
            q_frag[None, None, 1].fill(0.0)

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
            s: list[list[Any]] = [[], []]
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
                    cute.make_layout((2, 32, 2, self.heads), stride=(1, 2, 64, d)),
                )[None, lane, None, owned % 8]
                inv_ls = cutlass.select_(
                    ls > Float32(0.0), v_scale * cute.arch.rcp_approx(ls), Float32(0.0)
                )
                out_row.store((row_acc.load() * inv_ls).to(BFloat16))


@cache
def compile_sm90_swa(window: int, page_slots: int, query_rows: int, is_fp8: bool):
    assert_not_capturing("SM90 Ergo SWA attention")
    rows = cute.sym_int32()
    q_width = HEADS * HEAD_DIM
    slot_elems = 2 * HEAD_DIM
    kv_ty = Float8E4M3FN if is_fp8 else BFloat16
    kv = make_fake_tensor(
        kv_ty,
        (cute.sym_int32(), 1, page_slots, slot_elems),
        (cute.sym_int64(divisibility=CHUNK), cute.sym_int64(), slot_elems, 1),
        assumed_align=16,
    )
    return cute.compile(
        Sm90ErgoSwaKernel(window, page_slots, query_rows, is_fp8),
        make_fake_tensor(
            BFloat16,
            (rows, q_width),
            (cute.sym_int64(divisibility=CHUNK), 1),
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
        Float32(1.0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


_PRECOMPILED_KEYS: set[tuple[int, int, int, bool]] = set()
_FAILED_KEYS: set[tuple[int, int, int, bool]] = set()
_FIRST_CALL_LOGGED: bool = False


def _precompile_rows() -> tuple[int, ...]:
    raw = os.environ.get("ERGO_SM90_SWA_QUERY_ROWS", "1,7,8,9").strip()
    out = []
    for tok in raw.split(","):
        tok = tok.strip()
        if tok:
            v = int(tok)
            if 1 <= v <= 16:
                out.append(v)
    return tuple(sorted(set(out))) or (1, 7, 8, 9)


def _max_reqs() -> int:
    try:
        return max(1, int(os.environ.get("ERGO_SM90_SWA_MAX_REQS", "16")))
    except ValueError:
        return 16


def _normalize_hkv1_kv(kv_cache: torch.Tensor) -> torch.Tensor | None:
    if kv_cache.dim() != 4:
        return None
    if kv_cache.dtype == torch.uint8:
        kv_cache = kv_cache.view(torch.float8_e4m3fn)
    if kv_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        return None
    _, hkv, page_slots, row = kv_cache.shape
    if (
        hkv != 1
        or row != 2 * HEAD_DIM
        or page_slots < SUBPAGE
        or (page_slots & (page_slots - 1)) != 0
    ):
        return None
    st = kv_cache.stride()
    if (
        st[2] != row
        or st[3] != 1
        or st[0] % CHUNK != 0
        or kv_cache.data_ptr() % 16 != 0
    ):
        return None
    expected_s1 = page_slots * row
    if st[1] != expected_s1:
        kv_cache = kv_cache.as_strided(
            kv_cache.shape, (st[0], expected_s1, st[2], st[3])
        )
    return kv_cache


def prepare_sm90_swa_attn(ergo_causal_lm) -> None:
    """Eagerly compile SM90a SWA decode kernels right after KV cache allocation
    (before CUDA graph capture)."""
    if os.environ.get("ERGO_SM90_SWA_ATTN", "0") != "1":
        return
    if torch.cuda.is_current_stream_capturing():
        return
    inner = getattr(ergo_causal_lm, "model", ergo_causal_lm)
    layers = getattr(inner, "layers", None)
    if not layers:
        return
    for layer in layers:
        attention_mod = getattr(layer, "attention", None)
        if attention_mod is None:
            continue
        attn = getattr(attention_mod, "attn", None)
        if attn is None:
            continue
        window = getattr(attn, "sliding_window", None)
        if window is None or window <= 0:
            continue
        kv_raw = getattr(attn, "kv_cache", None)
        if kv_raw is None or kv_raw.numel() == 0:
            continue
        kv = _normalize_hkv1_kv(kv_raw)
        if kv is None:
            continue
        major, _ = torch.cuda.get_device_capability(kv.device)
        if major < 9:
            return
        is_fp8 = kv.dtype == torch.float8_e4m3fn
        page_slots = int(kv.shape[2])
        qrows = _precompile_rows()
        compiled_any = False
        for qr in qrows:
            key = (window, page_slots, qr, is_fp8)
            if key in _PRECOMPILED_KEYS or key in _FAILED_KEYS:
                continue
            max_subpages = (window + qr + SUBPAGE - 1) // SUBPAGE + 1
            if max_subpages > 8 * WARPS:
                _FAILED_KEYS.add(key)
                continue
            try:
                compile_sm90_swa(window, page_slots, qr, is_fp8)
                _PRECOMPILED_KEYS.add(key)
                compiled_any = True
            except Exception as exc:
                _FAILED_KEYS.add(key)
                logger.warning_once(
                    "ERGO_SM90_SWA_ATTN precompile failed "
                    "(w=%d, p=%d, qr=%d, fp8=%s): %s",
                    window,
                    page_slots,
                    qr,
                    is_fp8,
                    repr(exc),
                )
        if compiled_any:
            logger.info_once(
                "ERGO_SM90_SWA_ATTN PRECOMPILED on SM%d "
                "(window=%d, page=%d, fp8=%s, rows=%s)",
                major * 10,
                window,
                page_slots,
                is_fp8,
                repr(qrows),
            )
        return


def try_sm90_swa_attn(attention_mod, q: torch.Tensor) -> torch.Tensor | None:
    """Attempt SM90a specialized SWA decode attention; return None on fallback."""
    if os.environ.get("ERGO_SM90_SWA_ATTN", "0") != "1":
        return None
    attn = attention_mod.attn
    window = getattr(attn, "sliding_window", None)
    if window is None or window <= 0:
        return None
    if attention_mod.q_size != HEADS * HEAD_DIM or attention_mod.head_dim != HEAD_DIM:
        return None
    if (
        not q.is_cuda
        or q.dtype != torch.bfloat16
        or q.dim() != 2
        or q.shape[1] != HEADS * HEAD_DIM
    ):
        return None

    md, _, kv_raw, _ = get_attention_context(attn.layer_name)
    if kv_raw is None or kv_raw.numel() == 0:
        return None
    kv = _normalize_hkv1_kv(kv_raw)
    if kv is None:
        return None
    is_fp8 = kv.dtype == torch.float8_e4m3fn
    page_slots = int(kv.shape[2])

    # Eager pre-compilation during profile_run (before CUDA graph capture).
    if not torch.cuda.is_current_stream_capturing():
        major, _ = torch.cuda.get_device_capability(q.device)
        if major < 9:
            return None
        for qr in _precompile_rows():
            key = (window, page_slots, qr, is_fp8)
            if key in _PRECOMPILED_KEYS or key in _FAILED_KEYS:
                continue
            max_subpages = (window + qr + SUBPAGE - 1) // SUBPAGE + 1
            if max_subpages > 8 * WARPS:
                _FAILED_KEYS.add(key)
                continue
            try:
                compile_sm90_swa(window, page_slots, qr, is_fp8)
                _PRECOMPILED_KEYS.add(key)
                logger.info_once(
                    "ERGO_SM90_SWA_ATTN LIVE on SM%d "
                    "(window=%d, page=%d, fp8=%s, precompiled=%s)",
                    major * 10,
                    window,
                    page_slots,
                    is_fp8,
                    repr(_precompile_rows()),
                )
            except Exception as exc:
                _FAILED_KEYS.add(key)
                logger.warning_once(
                    "ERGO_SM90_SWA_ATTN compile failed (w=%d, p=%d, qr=%d, fp8=%s): %s",
                    window,
                    page_slots,
                    qr,
                    is_fp8,
                    repr(exc),
                )
                return None

    if md is None or md.causal is not True:
        return None
    if (
        getattr(md, "use_cascade", False)
        or getattr(md, "mm_prefix_query_range_tensor", None) is not None
        or getattr(md, "rswa_prefix_lens", None) is not None
    ):
        return None

    dec = getattr(md, "decode", None)
    if dec is not None:
        # FlashInferMetadata path
        md_kind = "flashinfer"
        if (
            getattr(md, "num_prefills", 0) != 0
            or getattr(md, "num_prefill_tokens", 0) != 0
            or getattr(md, "prefill", None) is not None
        ):
            return None
        b = int(getattr(md, "num_decodes", 0))
        if b <= 0 or b > _max_reqs():
            return None
        if (
            getattr(dec, "q_cu_seq_lens", None) is not None
            or getattr(dec, "dcp_query_start_loc", None) is not None
        ):
            return None
        qr = int(getattr(dec, "q_len_per_req", 0))
        if not 1 <= qr <= 16:
            return None
        if int(md.num_decode_tokens) != b * qr or int(md.num_actual_tokens) != b * qr:
            return None
        bt = getattr(dec, "block_tables", None)
        lens = getattr(dec, "seq_lens", None)
    else:
        # FlashAttentionMetadata path
        # (used by backend_per_kind={"sliding_window": "FLASH_ATTN"})
        md_kind = "flash_attn"
        if (
            getattr(md, "num_prefill_reqs", 0) != 0
            or getattr(md, "num_prefill_tokens", 0) != 0
            or getattr(md, "dcp_context_kv_lens", None) is not None
        ):
            return None
        lens = getattr(md, "seq_lens", None)
        bt = getattr(md, "block_table", None)
        if lens is None or bt is None or lens.dim() != 1 or bt.dim() != 2:
            return None
        b = int(getattr(md, "num_decode_reqs", 0)) or int(lens.shape[0])
        if b <= 0 or b > _max_reqs():
            return None
        qr = int(getattr(md, "max_query_len", 0))
        if not 1 <= qr <= 16:
            return None
        # Pigeonhole proof: every req has 1 <= q_len_i <= max_query_len == qr,
        # so num_actual_tokens == b * qr guarantees uniform q_len_i == qr.
        if int(getattr(md, "num_actual_tokens", 0)) != b * qr:
            return None
        if bt.shape[0] > b:
            bt = bt[:b]
        if lens.shape[0] > b:
            lens = lens[:b]

    n_act = b * qr
    q_rows = int(q.shape[0])
    if q_rows < n_act:
        return None
    if q_rows != n_act and torch.cuda.is_current_stream_capturing():
        return None

    key = (window, page_slots, qr, is_fp8)
    if key not in _PRECOMPILED_KEYS:
        if key in _FAILED_KEYS or torch.cuda.is_current_stream_capturing():
            return None
        max_subpages = (window + qr + SUBPAGE - 1) // SUBPAGE + 1
        if max_subpages > 8 * WARPS:
            _FAILED_KEYS.add(key)
            return None
        try:
            compile_sm90_swa(window, page_slots, qr, is_fp8)
            _PRECOMPILED_KEYS.add(key)
        except Exception as exc:
            _FAILED_KEYS.add(key)
            logger.warning_once(
                "ERGO_SM90_SWA_ATTN compile failed for qr=%d: %s", qr, repr(exc)
            )
            return None

    if (
        bt is None
        or lens is None
        or bt.dtype != torch.int32
        or bt.dim() != 2
        or bt.shape[0] != b
        or bt.stride(1) != 1
        or lens.dtype != torch.int32
        or lens.shape != (b,)
        or lens.stride(0) != 1
    ):
        return None

    impl = getattr(attn, "impl", None)
    if impl is None or getattr(impl, "dcp_world_size", 1) != 1:
        return None
    if getattr(impl, "logits_soft_cap", None) not in (None, 0.0):
        return None
    if (
        getattr(impl, "sinks", None) is not None
        or getattr(impl, "alibi_slopes", None) is not None
    ):
        return None

    scale = float(impl.scale)
    k_scale = float(getattr(attn, "_k_scale_float", 1.0)) if is_fp8 else 1.0
    v_scale = float(getattr(attn, "_v_scale_float", 1.0)) if is_fp8 else 1.0
    if scale <= 0.0 or k_scale <= 0.0:
        return None

    # Allow zero-copy strided q (e.g. qkv[:, :1024] with stride 1280 % 16 == 0).
    q_in = q if q_rows == n_act else q[:n_act]
    qc = (
        q_in
        if (
            q_in.stride(1) == 1
            and q_in.stride(0) % CHUNK == 0
            and q_in.data_ptr() % 16 == 0
        )
        else q_in.contiguous()
    )
    if qc.data_ptr() % 16 != 0:
        return None
    out = torch.empty((q_rows, HEADS * HEAD_DIM), dtype=torch.bfloat16, device=q.device)
    if out.data_ptr() % 16 != 0:
        return None
    out_in = out if q_rows == n_act else out[:n_act]

    compile_sm90_swa(window, page_slots, qr, is_fp8)(
        qc,
        kv,
        bt,
        lens,
        out_in,
        float(scale * k_scale * LOG2E),
        float(v_scale),
    )
    global _FIRST_CALL_LOGGED
    if not _FIRST_CALL_LOGGED:
        _FIRST_CALL_LOGGED = True
        logger.info_once(
            "ERGO_SM90_SWA_ATTN FIRST CALL LIVE "
            "(md=%s, b=%d, qr=%d, window=%d, fp8=%s)",
            md_kind,
            b,
            qr,
            window,
            is_fp8,
        )
    return out
