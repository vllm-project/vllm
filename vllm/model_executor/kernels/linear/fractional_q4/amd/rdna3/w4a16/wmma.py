# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from ..types import W4A16WmmaConfig
from .common import (
    _CODE_BYTES,
    GROUP,
    _at,
    _base,
    _buf_load_v4,
    _buf_ptr,
    _buf_rsrc,
    _fma,
    _gep32,
    _lds_barrier,
    _load_v4,
    _load_x_bf16_v4_64,
    _min_u32,
    _pack_two_v4_to_v16i16,
    _raw,
    _save_v4,
    _seg_parts_for_n,
    _segment_ends,
    _select_f16_from_word,
    _sload_f_pair,
    _store_y_bf16_v4_64,
    _strix_extra_smem,
    _sum8_bf16_v4,
    _ty,
    _uniform_i32,
    _uniform_u32,
    _unpack_2words_v16i16,
    _vec,
    _wmma_bf16_wx,
    _wmma_tensors,
    _zeros_v8_f32,
)

_PERMLANE_LO = 0x76543210

_PERMLANE_HI = 0xFEDCBA98 - (1 << 32)


def _buf_store_v4(vec4, rsrc, voffset, soffset):
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.raw.ptr.buffer.store.v4i32",
        [vec4, rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(0))],
        [],
        [],
    )


def _load_x_bf16_v4(x_ptr, byte_offset):
    """128-bit global load of 8 BF16 elements (alignment=2 safe for odd BF16 ptrs)."""
    return llvm.load(_vec(4, "i32"), _gep32(x_ptr, byte_offset), alignment=2)


def _permlanex16_i32(val):
    return fx.rocdl.permlanex16(
        _ty("i32"),
        val,
        val,
        _raw(fx.Int32(_PERMLANE_LO)),
        _raw(fx.Int32(_PERMLANE_HI)),
        True,
        False,
    )


def _zeros_v8_i32_fresh():
    """Coalescer-proof zero `v8i32` (4x `v_dual_mov_b32`, guards gfx1151 LLVM bug)."""
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in range(8):
        z = llvm.inline_asm(
            _ty("i32"),
            [],
            "v_mov_b32 $0, 0",
            "=v",
            has_side_effects=True,
            is_align_stack=False,
        )
        out = llvm.insertelement(out, z, _raw(fx.Int32(i)))
    return out


def _zeros_v8_f32_fresh():
    """Coalescer-proof zero `v8f32` for GFX11 `v_wmma_f32_16x16x16_bf16`."""
    return llvm.bitcast(_vec(8, "f32"), _zeros_v8_i32_fresh())


def _save_v4_list(rmem, offset, vecs):
    for i, vec in enumerate(vecs):
        _save_v4(rmem, offset + i * 4, vec)


def _load_v4_list(rmem, offset, count):
    return [_load_v4(rmem, offset + i * 4) for i in fx.range_constexpr(count)]


def _save_words8(rmem, offset, words8):
    for j in fx.range_constexpr(8):
        rmem[offset + j] = fx.Int32(words8[j])


def _load_words8(rmem, offset):
    return tuple(fx.Int32(rmem[offset + j]) for j in fx.range_constexpr(8))


@functools.cache
def _build_w4a16_wmma(
    _device, k, seg_parts, stage_k, tm, tn, waves_m, waves_n, bulk, depth, w_hint
):
    """Specialize the wave grid and pipeline once. M, N and LDS padding stay dynamic."""
    groups = k // GROUP
    ends = _segment_ends(seg_parts, groups)
    BM = 16 * tm * waves_m
    WAVES = waves_m * waves_n
    THREADS = 32 * WAVES
    STAGES = GROUP // stage_k
    LANES = stage_k // 8
    ROWS = THREADS // LANES
    ROW_ITERS = (BM + ROWS - 1) // ROWS
    BLOCKS = stage_k // 32
    ACC_N = tm * tn * 8
    EP_WAVE_BYTES = tm * tn * 512

    # K256 keeps its sums next to X. Shorter stages reuse X slots within
    # a group, so their two half sums need independent ping-pong buffers.
    FULL_SUM = bulk and STAGES == 1
    SHUFFLES = 5 if FULL_SUM else min(4, LANES.bit_length() - 1)
    X_BYTES = BM * stage_k * 2
    SUM_BYTES = BM * 4
    SLOT_BYTES = X_BYTES + (SUM_BYTES * (1 if FULL_SUM else 2) if STAGES == 1 else 0)
    SX_LO_BASE = 2 * X_BYTES
    SX_HI_BASE = SX_LO_BASE + 2 * SUM_BYTES
    TOTAL_LDS_BASE = 2 * SLOT_BYTES if STAGES == 1 else SX_HI_BASE + 2 * SUM_BYTES
    # Keep cold FP32 segment totals out of registers on larger rolling tiles.
    LDS_TOTAL = not bulk and tm > 1 and seg_parts > 1
    TOTAL_BYTES = THREADS * ACC_N * 4 if LDS_TOTAL else 0
    LDS_BYTES = max(TOTAL_LDS_BASE + TOTAL_BYTES, WAVES * EP_WAVE_BYTES)
    LDS_DW = LDS_BYTES // 4
    policy = "bulk" if bulk else f"fifo{depth}"
    kname = (
        f"gfx11_w4a16_wmma_{policy}_m{BM}_n{16 * tn * waves_n}_bk{stage_k}"
        f"_k{k}_w{waves_m}x{waves_n}_s{seg_parts}_h{w_hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def _rdna3_w4a16_wmma(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        x_ptr = _base(x)
        qw_rsrc = _buf_rsrc(qw)
        ws_ptr = _buf_ptr(ws)
        of_ptr = _buf_ptr(off)
        if const_expr(bulk):
            y_rsrc = _buf_rsrc(y)
        else:
            y_ptr = _base(y)

        shared = fx.SharedAllocator()
        lds_arr = shared.allocate(fx.Array[fx.Int32, LDS_DW, 16]).peek()
        lds_ptr = fx.to_llvm_ptr(lds_arr.ptr)

        m_u = fx.Uint32(_raw(m))
        n_u = fx.Uint32(_raw(n))
        last_row = m_u - fx.Uint32(1)
        max_tiles16 = n_u >> fx.Uint32(4)

        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid & fx.Uint32(31)
        sub = lane & fx.Uint32(15)
        half = lane >> fx.Uint32(4)
        odd = _raw(half == fx.Uint32(1))
        wave = _uniform_u32(tid >> fx.Uint32(5))
        if const_expr(waves_m == 1):
            wave_n = wave
            wave_m = fx.Uint32(0)
        else:
            wave_n = _uniform_u32(wave & fx.Uint32(waves_n - 1))
            wave_m = _uniform_u32(wave // fx.Uint32(waves_n))
        row0 = fx.Uint32(fx.block_idx.y) * fx.Uint32(BM)
        w_row0 = wave_m * fx.Uint32(16 * tm)
        tile_base = fx.Uint32(fx.block_idx.x) * fx.Uint32(waves_n * tn)
        tile_base = tile_base + wave_n * fx.Uint32(tn)
        t_ok = []
        t_idx = []
        w_soff_bases = []
        w_voffs = []
        f_dw_bases = []
        for jt in range_constexpr(tn):
            raw_t = tile_base + fx.Uint32(jt)
            t_ok.append(raw_t < (n_u >> fx.Uint32(4)))
            t_c = _min_u32(raw_t, max_tiles16 - fx.Uint32(1))
            t_idx.append(t_c)
            s32 = t_c >> fx.Uint32(1)
            s16 = t_c & fx.Uint32(1)
            # Bulk loads fetch distinct K blocks in the two half-waves.
            # Rolling loads duplicate the same sub-tile to avoid a lane exchange.
            if const_expr(bulk):
                w_soff_bases.append(_uniform_u32(s32 * (16 * k) + s16 * 256))
                w_voffs.append(half * 512 + sub * 16)
            else:
                w_soff_bases.append(_uniform_u32(s32 * fx.Uint32(16 * k)))
                w_voffs.append(sub * fx.Uint32(16) + s16 * fx.Uint32(256))
            f_dw_bases.append(
                _uniform_i32(
                    fx.Int32(_raw(s32 * fx.Uint32(groups * 16) + s16 * fx.Uint32(8)))
                )
            )

        k_i64 = fx.Int64(k)
        x_lane = lane if const_expr(LANES == 32) else lane & fx.Uint32(LANES - 1)
        if const_expr(STAGES == 4):
            x_row = tid >> fx.Uint32(3)
        else:
            x_row = wave if const_expr(STAGES == 1) else wave * fx.Uint32(2) + half
        sub_swiz = sub & fx.Uint32(7)
        g_last = fx.Uint32(groups - 1)
        c_75 = fx.Float32(7.5)

        def fetch_x(g, stage: int, it: int):
            r = x_row + fx.Uint32(it * ROWS)
            if const_expr((it + 1) * ROWS > BM):
                r = _min_u32(r, fx.Uint32(BM - 1))
            src = _min_u32(row0 + r, last_row)
            col = (
                g * fx.Uint32(GROUP)
                + fx.Uint32(stage * stage_k)
                + x_lane * fx.Uint32(8)
            )
            if const_expr(bulk):
                return _load_x_bf16_v4(
                    x_ptr,
                    (src * k + x_lane * 8) * 2
                    + (g * (GROUP * 2) + stage * stage_k * 2),
                )
            return _load_x_bf16_v4_64(
                x_ptr, (fx.Int64(_raw(src)) * k_i64 + fx.Int64(_raw(col))) * fx.Int64(2)
            )

        def commit_x(buf, sx, stage: int, it: int, xv):
            # Preserve the G256 reduction tree. K64 combines adjacent quarters
            # before adding the two half sums, K128 writes one half per stage.
            r = x_row + fx.Uint32(it * ROWS)
            swizzle = (x_lane & fx.Uint32(24)) | (
                (x_lane & fx.Uint32(7)) ^ (r & fx.Uint32(7))
            )
            addr = buf + r * fx.Uint32(stage_k * 2) + swizzle * fx.Uint32(16)
            s = _sum8_bf16_v4(xv)
            for shift in range_constexpr(SHUFFLES):
                s = s + fx.gpu.shuffle_xor(s, 1 << shift, 32)
            leader = (
                lane if const_expr(FULL_SUM) else lane & fx.Uint32((1 << SHUFFLES) - 1)
            ) == fx.Uint32(0)
            if const_expr(STAGES == 1 and not bulk):
                sx = sx + half * fx.Uint32(SUM_BYTES)
            if const_expr((it + 1) * ROWS > BM):
                valid = wave + fx.Uint32(it * WAVES) < fx.Uint32(BM // STAGES)
                if valid:
                    llvm.store(xv, _gep32(lds_ptr, addr), alignment=16)
                leader = leader & valid
            else:
                llvm.store(xv, _gep32(lds_ptr, addr), alignment=16)
            if leader:
                ptr = _gep32(lds_ptr, sx + r * fx.Uint32(4))
                if const_expr(STAGES == 4 and stage % 2 == 1):
                    s = fx.Float32(llvm.load(_ty("f32"), ptr, alignment=4)) + s
                llvm.store(_raw(s), ptr, alignment=4)

        def load_xb(buf, rm: int, step: int):
            r = w_row0 + fx.Uint32(rm * 16) + sub
            base = buf + r * fx.Uint32(stage_k * 2)
            cols = [
                fx.Uint32((2 * step) & 24) | (fx.Uint32((2 * step + i) & 7) ^ sub_swiz)
                for i in range_constexpr(2)
            ]
            words = [
                llvm.load(
                    _vec(4, "i32"),
                    _gep32(lds_ptr, base + col * fx.Uint32(16)),
                    alignment=16,
                )
                for col in cols
            ]
            return _pack_two_v4_to_v16i16(words[0], words[1])

        def fetch_factors(g):
            scales, offsets = [], []
            g_dw = fx.Int32(_raw(g)) * fx.Int32(16)
            for jt in range_constexpr(tn):
                ws_t, of_t = _sload_f_pair(
                    ws_ptr,
                    of_ptr,
                    _uniform_i32(f_dw_bases[jt] + g_dw),
                    interleave=not bulk,
                )
                scales.append(ws_t)
                offsets.append(of_t)
            return scales, offsets

        def load_sums(lo, hi):
            rows = []
            for rm in range_constexpr(tm):
                offset = (w_row0 + fx.Uint32(rm * 16) + sub) * fx.Uint32(4)
                s = fx.Float32(
                    llvm.load(_ty("f32"), _gep32(lds_ptr, lo + offset), alignment=4)
                )
                if const_expr(not FULL_SUM):
                    s = s + fx.Float32(
                        llvm.load(_ty("f32"), _gep32(lds_ptr, hi + offset), alignment=4)
                    )
                rows.append(s)
            return rows

        part = fx.make_rmem_tensor(ACC_N, fx.Float32)
        part.fill(0)
        total = fx.make_rmem_tensor(
            ACC_N if seg_parts > 1 and not LDS_TOTAL else 1, fx.Float32
        )
        total.fill(0)
        tot_wave_base = fx.Uint32(TOTAL_LDS_BASE) + wave * fx.Uint32(32 * ACC_N * 4)

        def save_segment(first: bool):
            for v in range_constexpr(ACC_N):
                val = fx.Float32(part[v])
                if const_expr(LDS_TOTAL):
                    ptr = _gep32(
                        lds_ptr,
                        tot_wave_base + (fx.Uint32(v * 32) + lane) * fx.Uint32(4),
                    )
                    if const_expr(not first):
                        val = fx.Float32(llvm.load(_ty("f32"), ptr, alignment=4)) + val
                    llvm.store(_raw(val), ptr, alignment=4)
                else:
                    if const_expr(not first):
                        val = fx.Float32(total[v]) + val
                    total[v] = val
                part[v] = fx.Float32(0.0)

        def accumulate(g_u, d_grid, sx_rows, ws_list, of_list):
            for jt in range_constexpr(tn):
                ws_cur, of_cur = ws_list[jt], of_list[jt]
                for v in range_constexpr(8):
                    w_sc = _select_f16_from_word(ws_cur[v], odd)
                    z_of = _select_f16_from_word(of_cur[v], odd) + c_75
                    for rm in range_constexpr(tm):
                        idx = rm * tn + jt
                        base_p = idx * 8
                        part[base_p + v] = _fma(
                            w_sc,
                            _fma(z_of, sx_rows[rm], fx.Float32(_at(d_grid[idx], v))),
                            fx.Float32(part[base_p + v]),
                        )
            if const_expr(seg_parts > 1):
                if g_u == fx.Uint32(ends[0]):
                    save_segment(True)
                else:
                    is_end = g_u == fx.Uint32(ends[1])
                    for e_i in range_constexpr(2, len(ends)):
                        is_end = is_end | (g_u == fx.Uint32(ends[e_i]))
                    if is_end:
                        save_segment(False)

        def mma_step(dots, wa, buf, step: int):
            for rm in range_constexpr(tm):
                dots[rm] = _wmma_bf16_wx(wa, load_xb(buf, rm, step), dots[rm])
                if const_expr(
                    not bulk and stage_k == 128 and (rm == 0 or step % 2 == 0)
                ):
                    fx.rocdl.sched_barrier(0)
            return dots

        if const_expr(bulk):
            # Each b128 per lane covers four K16 steps after half-wave exchange.
            VECTORS = stage_k // 64
            UNROLL = 2 if STAGES == 1 and groups % 2 == 0 else 1
            w_q = fx.make_rmem_tensor(VECTORS * 4, fx.Int32)
            ws_q = fx.make_rmem_tensor(8, fx.Int32)
            of_q = fx.make_rmem_tensor(8, fx.Int32)
            is_half0 = _raw(half == fx.Uint32(0))

            def fetch_bulk(g, stage: int):
                soff = w_soff_bases[0] + g * _CODE_BYTES
                return [
                    _buf_load_v4(
                        qw_rsrc, w_voffs[0] + (stage * VECTORS + p) * 1024, soff, w_hint
                    )
                    for p in range_constexpr(VECTORS)
                ]

            def compute_bulk(vecs, buf, dots):
                for p in range_constexpr(VECTORS):
                    words = [_at(vecs[p], i) for i in range_constexpr(4)]
                    # Delay the second exchange until the first WMMA for K256.
                    other = []
                    if const_expr(not FULL_SUM):
                        other = [_permlanex16_i32(words[i]) for i in range_constexpr(4)]
                    for ks in range_constexpr(4):
                        idx = 2 * (ks & 1)
                        if const_expr(FULL_SUM and ks < 2):
                            other.append(_permlanex16_i32(words[idx]))
                            other.append(_permlanex16_i32(words[idx + 1]))
                        a, b = (words, other) if const_expr(ks < 2) else (other, words)
                        wa = _unpack_2words_v16i16(
                            llvm.select(is_half0, a[idx], b[idx]),
                            llvm.select(is_half0, a[idx + 1], b[idx + 1]),
                        )
                        dots = mma_step(dots, wa, buf, 4 * p + ks)
                return dots

            x0 = [fetch_x(fx.Uint32(0), 0, it) for it in range_constexpr(ROW_ITERS)]
            _save_v4_list(w_q, 0, fetch_bulk(fx.Uint32(0), 0))
            ws0, of0 = fetch_factors(fx.Uint32(0))
            _save_words8(ws_q, 0, ws0[0])
            _save_words8(of_q, 0, of0[0])
            for it in range_constexpr(ROW_ITERS):
                commit_x(
                    fx.Uint32(0),
                    fx.Uint32(X_BYTES if FULL_SUM else SX_LO_BASE),
                    0,
                    it,
                    x0[it],
                )
            _lds_barrier()

            # Pair even K256 groups so only every other load crosses the loop
            # boundary. K128 ping-pongs between halves of the same group.
            for pair in range(groups // UNROLL):
                for u in range_constexpr(UNROLL):
                    g = fx.Uint32(_raw(pair)) * UNROLL + u
                    gn = (
                        g + 1 if const_expr(u + 1 < UNROLL) else _min_u32(g + 1, g_last)
                    )
                    bit = fx.Uint32(u) if const_expr(UNROLL == 2) else g & 1
                    for stage in range_constexpr(STAGES):
                        last = stage == STAGES - 1
                        sn = (stage + 1) % STAGES
                        src_g = gn if const_expr(last) else g
                        if const_expr(FULL_SUM):
                            buf = bit * SLOT_BYTES
                            nxt = (bit ^ 1) * SLOT_BYTES
                            lo = buf + X_BYTES
                            hi = lo
                            sx = nxt + X_BYTES
                        else:
                            buf = fx.Uint32(stage * X_BYTES)
                            nxt = fx.Uint32(sn * X_BYTES)
                            lo = fx.Uint32(SX_LO_BASE) + bit * SUM_BYTES
                            hi = fx.Uint32(SX_HI_BASE) + bit * SUM_BYTES
                            sx = (
                                fx.Uint32(SX_LO_BASE) + (bit ^ 1) * SUM_BYTES
                                if const_expr(last)
                                else hi
                            )
                        x_next = [
                            fetch_x(src_g, sn, it) for it in range_constexpr(ROW_ITERS)
                        ]
                        fx.rocdl.sched_barrier(0)
                        w_next = fetch_bulk(src_g, sn)
                        if const_expr(last):
                            ws_next, of_next = fetch_factors(gn)
                        fx.rocdl.sched_barrier(0)
                        if const_expr(stage == 0 and u == 0):
                            w_cur = _load_v4_list(w_q, 0, VECTORS)
                        if const_expr(last and u == 0):
                            scales = [_load_words8(ws_q, 0)]
                            offsets = [_load_words8(of_q, 0)]
                        if const_expr(FULL_SUM):
                            sx_rows = load_sums(lo, hi)
                        if const_expr(stage == 0):
                            dots = [_zeros_v8_f32_fresh() for _ in range_constexpr(tm)]
                        dots = compute_bulk(w_cur, buf, dots)
                        if const_expr(last):
                            if const_expr(not FULL_SUM):
                                sx_rows = load_sums(lo, hi)
                            accumulate(g, dots, sx_rows, scales, offsets)
                            if const_expr(u == UNROLL - 1):
                                _save_v4_list(w_q, 0, w_next)
                                _save_words8(ws_q, 0, ws_next[0])
                                _save_words8(of_q, 0, of_next[0])
                            else:
                                scales, offsets = ws_next, of_next
                        w_cur = w_next
                        for it in range_constexpr(ROW_ITERS):
                            commit_x(nxt, sx, sn, it, x_next[it])
                        _lds_barrier()
        else:

            def fetch_w_blk_all(g_u, blk_idx: int):
                g_off = g_u * fx.Uint32(_CODE_BYTES) + fx.Uint32(blk_idx * 512)
                return [
                    _buf_load_v4(
                        qw_rsrc,
                        w_voffs[jt],
                        _uniform_u32(w_soff_bases[jt] + g_off),
                        w_hint,
                    )
                    for jt in range_constexpr(tn)
                ]

            def compute_block(vecs, buf, block: int, dots):
                for ks in range_constexpr(2):
                    step = 2 * block + ks
                    if const_expr(STAGES == 4):
                        xs = [load_xb(buf, rm, step) for rm in range_constexpr(tm)]
                    for jt in range_constexpr(tn):
                        wa = _unpack_2words_v16i16(
                            _at(vecs[jt], 2 * ks), _at(vecs[jt], 2 * ks + 1)
                        )
                        if const_expr(STAGES != 4):
                            dots = mma_step(dots, wa, buf, step)
                        else:
                            for rm in range_constexpr(tm):
                                idx = rm * tn + jt
                                dots[idx] = _wmma_bf16_wx(wa, xs[rm], dots[idx])
                return dots

            w_fifo = fx.make_rmem_tensor(depth * tn * 4, fx.Int32)
            x0 = [fetch_x(fx.Uint32(0), 0, it) for it in range_constexpr(ROW_ITERS)]
            for d in range_constexpr(depth):
                _save_v4_list(w_fifo, d * tn * 4, fetch_w_blk_all(fx.Uint32(0), d))
            for it in range_constexpr(ROW_ITERS):
                commit_x(
                    fx.Uint32(0),
                    fx.Uint32(X_BYTES if STAGES == 1 else SX_LO_BASE),
                    0,
                    it,
                    x0[it],
                )
            _lds_barrier()

            for step in range(fx.Int32(groups)):
                g = fx.Uint32(_raw(step))
                bit = g & fx.Uint32(1)
                gn = _min_u32(g + fx.Uint32(1), g_last)
                if const_expr(STAGES == 1):
                    lo = bit * fx.Uint32(SLOT_BYTES) + fx.Uint32(X_BYTES)
                    hi = lo + fx.Uint32(SUM_BYTES)
                    sx_rows = load_sums(lo, hi)
                else:
                    lo = fx.Uint32(SX_LO_BASE) + bit * fx.Uint32(SUM_BYTES)
                    hi = fx.Uint32(SX_HI_BASE) + bit * fx.Uint32(SUM_BYTES)

                dots = [_zeros_v8_f32() for _ in range_constexpr(tm * tn)]
                ring = [
                    _load_v4_list(w_fifo, d * tn * 4, tn)
                    for d in range_constexpr(depth)
                ]
                for stage in range_constexpr(STAGES):
                    sn = (stage + 1) % STAGES
                    src_g = gn if const_expr(sn == 0) else g
                    if const_expr(STAGES == 1):
                        buf = bit * fx.Uint32(SLOT_BYTES)
                        nxt = (bit ^ fx.Uint32(1)) * fx.Uint32(SLOT_BYTES)
                        sx = nxt + fx.Uint32(X_BYTES)
                    else:
                        buf = fx.Uint32((stage & 1) * X_BYTES)
                        nxt = fx.Uint32((sn & 1) * X_BYTES)
                        if const_expr(sn == 0):
                            sx = fx.Uint32(SX_LO_BASE) + (
                                bit ^ fx.Uint32(1)
                            ) * fx.Uint32(SUM_BYTES)
                        else:
                            sx = lo if const_expr(sn < STAGES // 2) else hi

                    # Stagger X loads behind weight prefetch. With quarters,
                    # prefetch both rows before issuing the two weight blocks.
                    if const_expr(STAGES == 4):
                        x_next = [
                            fetch_x(src_g, sn, it) for it in range_constexpr(ROW_ITERS)
                        ]
                    prev = None
                    for b in range_constexpr(BLOCKS):
                        idx = stage * BLOCKS + b
                        if const_expr(STAGES != 4 and b < ROW_ITERS):
                            xv = fetch_x(src_g, sn, b)
                        if const_expr(idx == (7 if STAGES == 4 else 6)):
                            scales, offsets = fetch_factors(g)
                        cur = ring[0]
                        pf = idx + depth
                        vecs = fetch_w_blk_all(g if const_expr(pf < 8) else gn, pf % 8)
                        ring = ring[1:] + [vecs]
                        fx.rocdl.sched_barrier(0)
                        if const_expr(STAGES == 4):
                            if const_expr(b == 1):
                                for it in range_constexpr(ROW_ITERS):
                                    commit_x(nxt, sx, sn, it, x_next[it])
                        else:
                            if const_expr(b > 0 and b <= ROW_ITERS):
                                commit_x(nxt, sx, sn, b - 1, prev)
                                if const_expr(STAGES == 2):
                                    fx.rocdl.sched_barrier(0)
                            if const_expr(b < ROW_ITERS):
                                prev = xv
                        dots = compute_block(cur, buf, b, dots)
                        fx.rocdl.sched_barrier(0)
                    if const_expr(STAGES != 4 and ROW_ITERS == BLOCKS):
                        commit_x(nxt, sx, sn, ROW_ITERS - 1, prev)
                        fx.rocdl.sched_barrier(0)
                    if const_expr(STAGES == 4 or sn != 0):
                        _lds_barrier()

                for d in range_constexpr(depth):
                    _save_v4_list(w_fifo, d * tn * 4, ring[d])
                if const_expr(STAGES != 1):
                    sx_rows = load_sums(lo, hi)
                accumulate(g, dots, sx_rows, scales, offsets)
                if const_expr(STAGES != 4):
                    _lds_barrier()

        if const_expr(LDS_TOTAL):
            for v in range_constexpr(ACC_N):
                part[v] = fx.Float32(
                    llvm.load(
                        _ty("f32"),
                        _gep32(
                            lds_ptr,
                            tot_wave_base + (fx.Uint32(v * 32) + lane) * fx.Uint32(4),
                        ),
                        alignment=4,
                    )
                )
            _lds_barrier()
        elif const_expr(seg_parts > 1):
            for v in range_constexpr(ACC_N):
                part[v] = fx.Float32(total[v])
        # Union-LDS coalesced 16-byte BF16 epilogue store.
        wave_lds = wave * fx.Uint32(EP_WAVE_BYTES)
        for rm in range_constexpr(tm):
            for jt in range_constexpr(tn):
                tile_lds = wave_lds + fx.Uint32((rm * tn + jt) * 512)
                row_lds = tile_lds + sub * fx.Uint32(32)
                base_p = (rm * tn + jt) * 8
                for v in range_constexpr(8):
                    bf16_v = llvm.fptrunc(
                        _ty("bf16"), _raw(fx.Float32(part[base_p + v]))
                    )
                    col_in_tile = fx.Uint32(2 * v) + half
                    llvm.store(
                        bf16_v,
                        _gep32(lds_ptr, row_lds + col_in_tile * fx.Uint32(2)),
                        alignment=2,
                    )
        _lds_barrier()

        ep_r = lane >> fx.Uint32(1)
        ep_hc = lane & fx.Uint32(1)
        for rm in range_constexpr(tm):
            out_row = row0 + w_row0 + fx.Uint32(rm * 16) + ep_r
            for jt in range_constexpr(tn):
                tile_lds = wave_lds + fx.Uint32((rm * tn + jt) * 512)
                v4_bf16 = llvm.load(
                    _vec(4, "i32"),
                    _gep32(
                        lds_ptr, tile_lds + ep_r * fx.Uint32(32) + ep_hc * fx.Uint32(16)
                    ),
                    alignment=16,
                )
                if (out_row < m_u) & t_ok[jt]:
                    col_elem = t_idx[jt] * fx.Uint32(16) + ep_hc * fx.Uint32(8)
                    if const_expr(bulk):
                        _buf_store_v4(
                            v4_bf16, y_rsrc, (out_row * n_u + col_elem) * 2, fx.Int32(0)
                        )
                    else:
                        out_off_b = (
                            fx.Int64(_raw(out_row)) * fx.Int64(_raw(n_u))
                            + fx.Int64(_raw(col_elem))
                        ) * fx.Int64(2)
                        _store_y_bf16_v4_64(v4_bf16, y_ptr, out_off_b)

    @flyc.jit
    def _launch_w4a16_wmma(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _rdna3_w4a16_wmma(x, qw, ws, off, y, m, n).launch(
            grid=(grid_n, grid_m, 1),
            block=(THREADS, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    return _launch_w4a16_wmma, LDS_BYTES


def w4a16_wmma(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    config: W4A16WmmaConfig,
    is_strix: bool,
) -> torch.Tensor:
    m, k = x.shape
    n = ws.shape[0]
    out = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return out
    launch, static_lds = _build_w4a16_wmma(
        x.device,
        k,
        _seg_parts_for_n(n),
        config.stage_k,
        config.tiles_m,
        config.tiles_n,
        config.waves_m,
        config.waves_n,
        config.weight_load == "bulk",
        config.prefetch_depth,
        config.w_hint,
    )
    extra_smem = _strix_extra_smem(static_lds, config.lds_cap_kb) if is_strix else 0
    grid_n = (n + config.bn - 1) // config.bn
    grid_m = (m + config.bm - 1) // config.bm
    _run_compiled(
        launch,
        *_wmma_tensors(x, qw, ws, off, out),
        m,
        n,
        grid_n,
        grid_m,
        extra_smem,
        torch.cuda.current_stream(),
    )
    return out
