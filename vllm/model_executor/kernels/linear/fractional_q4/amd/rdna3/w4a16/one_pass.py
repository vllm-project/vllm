# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

from ...types import GROUP as GROUP
from ..types import OnePassW4A16Config
from .common import _lds_barrier, _unpack_2words_v16i16, _wmma_bf16_wx

_FACTOR_BYTES = 64

_PERMLANE_LO = 0x76543210

_PERMLANE_HI = 0xFEDCBA98 - (1 << 32)

_compiled: dict[tuple, Callable[..., None]] = {}

_builders: dict[tuple, tuple[Callable, int]] = {}


def _ty(name: str):
    return {
        "i8": lambda: ir.IntegerType.get_signless(8),
        "i16": lambda: ir.IntegerType.get_signless(16),
        "i32": lambda: ir.IntegerType.get_signless(32),
        "i64": lambda: ir.IntegerType.get_signless(64),
        "f16": ir.F16Type.get,
        "bf16": ir.BF16Type.get,
        "f32": ir.F32Type.get,
    }[name]()


def _vec(n: int, name: str):
    return ir.VectorType.get([n], _ty(name))


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _base(tensor):
    return fx.to_llvm_ptr(fx.get_iter(tensor))


def _gep(ptr, offset):
    flags = llvm.GEPNoWrapFlags.none
    if isinstance(offset, int):
        return llvm.getelementptr(ptr.type, ptr, [], [offset], _ty("i8"), flags)
    wide = llvm.zext(_ty("i64"), _raw(offset))
    return llvm.getelementptr(ptr.type, ptr, [wide], [-(2**31)], _ty("i8"), flags)


def _at(vector, index: int):
    return llvm.extractelement(vector, _raw(fx.Int32(index)))


def _fma(a, b, c):
    return fx.Float32(llvm.intr_fma(_raw(a), _raw(b), _raw(c)))


def _min_u32(a, b):
    return fx.Uint32(fx.arith.minui(_raw(a), _raw(b)))


def _uniform(value):
    return fx.Uint32(fx.rocdl.readfirstlane(_ty("i32"), _raw(value)))


def _buf_rsrc(tensor):
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(fx.rocdl.make_buffer_tensor(tensor)))


def _buf_load_v4(rsrc, voffset, soffset, hint: int = 0):
    return llvm.call_intrinsic(
        _vec(4, "i32"),
        "llvm.amdgcn.raw.ptr.buffer.load.v4i32",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )


def _load_x_v4(x_ptr, byte_offset):
    """128-bit global load of 8 BF16 activations (alignment=2 safe for odd ptrs)."""
    return llvm.load(_vec(4, "i32"), _gep(x_ptr, byte_offset), alignment=2)


def _buf_load_f16(rsrc, voffset, soffset, hint: int = 0):
    half = llvm.call_intrinsic(
        _ty("f16"),
        "llvm.amdgcn.raw.ptr.buffer.load.f16",
        [rsrc, _raw(voffset), _raw(soffset), _raw(fx.Int32(hint))],
        [],
        [],
    )
    return fx.Float32(llvm.fpext(_ty("f32"), half))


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


def _permlanex16_f32(val: fx.Float32) -> fx.Float32:
    bits = llvm.bitcast(_ty("i32"), _raw(val))
    swapped = _permlanex16_i32(bits)
    return fx.Float32(llvm.bitcast(_ty("f32"), swapped))


def _readlane_f32(val: fx.Float32, lane_idx: int) -> fx.Float32:
    bits = llvm.bitcast(_ty("i32"), _raw(val))
    got = fx.rocdl.readlane(_ty("i32"), bits, _raw(fx.Int32(lane_idx)))
    return fx.Float32(llvm.bitcast(_ty("f32"), got))


def _accum_sx_v4(a_vec, sx_half: fx.Float32) -> fx.Float32:
    """Exact FP32 sum of 8 BF16 elements packed in `v4i32`."""
    mask_hi = fx.Uint32(0xFFFF0000)
    sh16 = fx.Uint32(16)
    for i in fx.range_constexpr(4):
        u = fx.Uint32(_at(a_vec, i))
        lo = fx.Float32(llvm.bitcast(_ty("f32"), _raw(u << sh16)))
        hi = fx.Float32(llvm.bitcast(_ty("f32"), _raw(u & mask_hi)))
        sx_half = sx_half + lo
        sx_half = sx_half + hi
    return sx_half


def _pack_gfx11_a_v16i16(a_mine, is_half0):
    """Exchange 4 dwords between wave halves to form `v16i16` for GFX11 WMMA."""
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in fx.range_constexpr(4):
        mine = _at(a_mine, i)
        peer = _permlanex16_i32(mine)
        lo = llvm.select(is_half0, mine, peer)
        hi = llvm.select(is_half0, peer, mine)
        out = llvm.insertelement(out, lo, _raw(fx.Int32(i)))
        out = llvm.insertelement(out, hi, _raw(fx.Int32(4 + i)))
    return llvm.bitcast(_vec(16, "i16"), out)


def _strix_extra_smem(static_lds_bytes: int, lds_cap_kb: int) -> int:
    if lds_cap_kb <= 0:
        return 0
    cap_bytes = min(lds_cap_kb, 64) * 1024
    return max(0, cap_bytes - static_lds_bytes)


def _get_w4a16_launcher(
    k: int,
    waves_m: int,
    waves_n: int,
    kw: int,
    w_hint: int,
) -> tuple[Callable, int]:
    key = ("w4a16_1pass", k, waves_m, waves_n, kw, w_hint)
    if key in _builders:
        return _builders[key]

    groups = k // GROUP
    assert groups % kw == 0, f"K={k} (G={groups}) must divide by KW={kw}"
    g_per_wave = groups // kw
    n_blk = g_per_wave * 8
    threads = 32 * waves_m * waves_n * kw
    # Only k_wave in 1..KW-1 need LDS slots (k_wave=0 keeps its own total in
    # registers). Layout: [waves_m, waves_n, kw-1, 16, 32] f32 -> 0 bank conflicts.
    lds_floats = waves_m * waves_n * (kw - 1) * 16 * 32 if kw > 1 else 0
    static_lds_bytes = lds_floats * 4
    kname = f"gfx11_w4a16_one_pass_k{k}_wm{waves_m}wn{waves_n}kw{kw}_h{w_hint}"

    @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    def _rdna3_w4a16_one_pass(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m_i32: fx.Int32,
        n_i32: fx.Int32,
    ):
        x_ptr = _base(x)
        qw_rsrc = _buf_rsrc(qw)
        ws_rsrc = _buf_rsrc(ws)
        off_rsrc = _buf_rsrc(off)
        y_ptr = _base(y)

        tid = fx.Uint32(fx.thread_idx.x)
        lane = tid % fx.Uint32(32)
        wave = _uniform(tid // fx.Uint32(32))
        pos = lane % fx.Uint32(16)
        half = lane // fx.Uint32(16)
        is_half0 = _raw(half == fx.Uint32(0))

        k_wave = _uniform(wave % fx.Uint32(kw))
        mn_wave = _uniform(wave // fx.Uint32(kw))
        wave_n = _uniform(mn_wave % fx.Uint32(waves_n))
        wave_m = _uniform(mn_wave // fx.Uint32(waves_n))

        m_u = fx.Uint32(_raw(m_i32))
        n_u = fx.Uint32(_raw(n_i32))
        n_strips = n_u // fx.Uint32(32)

        strip = fx.Uint32(fx.block_idx.x) * fx.Uint32(waves_n) + wave_n
        strip_ok = strip < n_strips
        strip_clamped = _min_u32(strip, n_strips - fx.Uint32(1))
        row0 = (fx.Uint32(fx.block_idx.y) * fx.Uint32(waves_m) + wave_m) * fx.Uint32(16)

        # Row clamped to [0, m-1] so tail lanes safely hit L0 cache.
        x_row = _min_u32(row0 + pos, m_u - fx.Uint32(1))
        x_voff = x_row * fx.Uint32(k * 2) + half * fx.Uint32(16)

        g0 = k_wave * fx.Uint32(g_per_wave)
        blk0 = g0 * fx.Uint32(8)

        # Strip-level byte bases (wave-uniform SGPR offsets).
        w_strip_base = strip_clamped * fx.Uint32(k * 16)
        f_strip_base = strip_clamped * fx.Uint32(groups * _FACTOR_BYTES)
        w_voff = lane * fx.Uint32(16)
        f_voff = lane * fx.Uint32(2)

        # Software-pipelined rolling weight prefetch (depth=2 across K256 groups).
        w_cur = _buf_load_v4(
            qw_rsrc, w_voff, w_strip_base + blk0 * fx.Uint32(512), w_hint
        )
        blk1 = blk0 + fx.Uint32(1 if n_blk > 1 else 0)
        w_nxt = _buf_load_v4(
            qw_rsrc, w_voff, w_strip_base + blk1 * fx.Uint32(512), w_hint
        )
        ws_cur = _buf_load_f16(ws_rsrc, f_voff, f_strip_base + g0 * fx.Uint32(64))
        off_cur = _buf_load_f16(off_rsrc, f_voff, f_strip_base + g0 * fx.Uint32(64))

        c_75 = fx.Float32(7.5)
        max_blk = blk0 + fx.Uint32(n_blk - 1)
        max_g = g0 + fx.Uint32(g_per_wave - 1)

        # Keep accumulators in rmem across the runtime group loop so MLIR
        # lowers clean loop-carried VGPRs with zero coalescer surprises.
        tot_r = fx.make_rmem_tensor(16, fx.Float32)
        tot_r.fill(0)
        dot_r = fx.make_rmem_tensor(16, fx.Float32)
        sx_r = fx.make_rmem_tensor(1, fx.Float32)
        w_cur_r = fx.make_rmem_tensor(4, fx.Int32)
        w_nxt_r = fx.make_rmem_tensor(4, fx.Int32)
        for j in fx.range_constexpr(4):
            w_cur_r[j] = fx.Int32(_at(w_cur, j))
            w_nxt_r[j] = fx.Int32(_at(w_nxt, j))
        sf_r = fx.make_rmem_tensor(2, fx.Float32)
        sf_r[0] = ws_cur
        sf_r[1] = off_cur

        for g_step in range(fx.Int32(g_per_wave)):
            g_loc = fx.Uint32(_raw(g_step))
            g = g0 + g_loc
            g_next = _min_u32(g + fx.Uint32(1), max_g)
            # Prefetch next group's scales and offsets right away.
            ws_nxt = _buf_load_f16(
                ws_rsrc, f_voff, f_strip_base + g_next * fx.Uint32(64)
            )
            off_nxt = _buf_load_f16(
                off_rsrc, f_voff, f_strip_base + g_next * fx.Uint32(64)
            )

            ws_mine = sf_r[0]
            off_mine = sf_r[1]
            ws_peer = _permlanex16_f32(ws_mine)
            off_peer = _permlanex16_f32(off_mine)
            ws0 = fx.Float32(llvm.select(is_half0, _raw(ws_mine), _raw(ws_peer)))
            ws1 = fx.Float32(llvm.select(is_half0, _raw(ws_peer), _raw(ws_mine)))
            z0 = (
                fx.Float32(llvm.select(is_half0, _raw(off_mine), _raw(off_peer))) + c_75
            )
            z1 = (
                fx.Float32(llvm.select(is_half0, _raw(off_peer), _raw(off_mine))) + c_75
            )

            dot_r.fill(0)
            sx_r[0] = fx.Float32(0.0)

            for b_step in range(fx.Int32(8)):
                b_u = fx.Uint32(_raw(b_step))
                blk_pref = _min_u32(g * fx.Uint32(8) + b_u + fx.Uint32(2), max_blk)
                w_pref = _buf_load_v4(
                    qw_rsrc,
                    w_voff,
                    w_strip_base + blk_pref * fx.Uint32(512),
                    w_hint,
                )
                w0 = _raw(w_cur_r[0])
                w1 = _raw(w_cur_r[1])
                w2 = _raw(w_cur_r[2])
                w3 = _raw(w_cur_r[3])

                dot0 = llvm.mlir_undef(_vec(8, "f32"))
                dot1 = llvm.mlir_undef(_vec(8, "f32"))
                for e in fx.range_constexpr(8):
                    dot0 = llvm.insertelement(dot0, _raw(dot_r[e]), _raw(fx.Int32(e)))
                    dot1 = llvm.insertelement(
                        dot1, _raw(dot_r[8 + e]), _raw(fx.Int32(e))
                    )
                sx_half = sx_r[0]

                for s in fx.range_constexpr(2):
                    x_soff = (
                        g * fx.Uint32(GROUP) + b_u * fx.Uint32(32) + fx.Uint32(s * 16)
                    ) * fx.Uint32(2)
                    a_mine = _load_x_v4(x_ptr, x_voff + x_soff)
                    sx_half = _accum_sx_v4(a_mine, sx_half)

                    wl = w0 if s == 0 else w2
                    wh = w1 if s == 0 else w3
                    p_wl = _permlanex16_i32(wl)
                    p_wh = _permlanex16_i32(wh)
                    t0_wl = llvm.select(is_half0, wl, p_wl)
                    t0_wh = llvm.select(is_half0, wh, p_wh)
                    t1_wl = llvm.select(is_half0, p_wl, wl)
                    t1_wh = llvm.select(is_half0, p_wh, wh)
                    a_op = _pack_gfx11_a_v16i16(a_mine, is_half0)
                    b0 = _unpack_2words_v16i16(t0_wl, t0_wh)
                    b1 = _unpack_2words_v16i16(t1_wl, t1_wh)
                    dot0 = _wmma_bf16_wx(a_op, b0, dot0)
                    dot1 = _wmma_bf16_wx(a_op, b1, dot1)
                    fx.rocdl.sched_barrier(0)

                for e in fx.range_constexpr(8):
                    dot_r[e] = fx.Float32(_at(dot0, e))
                    dot_r[8 + e] = fx.Float32(_at(dot1, e))
                sx_r[0] = sx_half

                for j in fx.range_constexpr(4):
                    w_cur_r[j] = w_nxt_r[j]
                    w_nxt_r[j] = fx.Int32(_at(w_pref, j))

            # In-register activation group sum -> 16 uniform SGPRs via readlane.
            sx_row = sx_r[0] + _permlanex16_f32(sx_r[0])
            sx_s = [_readlane_f32(sx_row, r) for r in range(16)]
            for e in fx.range_constexpr(8):
                sx_e = fx.Float32(
                    llvm.select(is_half0, _raw(sx_s[2 * e]), _raw(sx_s[2 * e + 1]))
                )
                v0 = _fma(z0, sx_e, dot_r[e])
                v1 = _fma(z1, sx_e, dot_r[8 + e])
                tot_r[e] = _fma(ws0, v0, tot_r[e])
                tot_r[8 + e] = _fma(ws1, v1, tot_r[8 + e])

            sf_r[0] = ws_nxt
            sf_r[1] = off_nxt

        def publish_col(col_half: int, e: int, val: fx.Float32):
            out_row = row0 + fx.Uint32(2 * e) + half
            out_col = strip_clamped * fx.Uint32(32) + fx.Uint32(col_half * 16) + pos
            if (out_row < m_u) & strip_ok:
                llvm.store(
                    llvm.fptrunc(_ty("bf16"), _raw(val)),
                    _gep(y_ptr, (out_row * n_u + out_col) * fx.Uint32(2)),
                    alignment=2,
                )

        if fx.const_expr(kw == 1):
            for e in fx.range_constexpr(8):
                publish_col(0, e, tot_r[e])
                publish_col(1, e, tot_r[8 + e])
        else:
            shared = fx.SharedAllocator()
            buf = shared.allocate(fx.Array[fx.Float32, lds_floats, 16]).peek()
            lds_ptr = buf.ptr
            # Bank-conflict-free layout: [mn_wave, k_wave-1, slot(0..15), lane(0..31)]
            mn_stride = (kw - 1) * 16 * 32
            kw_stride = 16 * 32
            mn_off = fx.Int32(_raw(mn_wave)) * fx.Int32(mn_stride)
            ln_i = fx.Int32(_raw(lane))
            if k_wave > fx.Uint32(0):
                base_idx = (
                    mn_off
                    + (fx.Int32(_raw(k_wave)) - fx.Int32(1)) * fx.Int32(kw_stride)
                    + ln_i
                )
                for slot in fx.range_constexpr(16):
                    fx.ptr_store(
                        tot_r[slot], lds_ptr + (base_idx + fx.Int32(slot * 32))
                    )
            _lds_barrier()
            if k_wave == fx.Uint32(0):
                for slot in fx.range_constexpr(16):
                    acc = tot_r[slot]
                    slot_base = mn_off + fx.Int32(slot * 32) + ln_i
                    for p in fx.range_constexpr(kw - 1):
                        other = fx.ptr_load(
                            lds_ptr + (slot_base + fx.Int32(p * kw_stride)),
                            result_type=fx.Float32,
                        )
                        acc = acc + other
                    publish_col(slot // 8, slot % 8, acc)

    @flyc.jit
    def _launch_w4a16_one_pass(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        y: fx.Tensor,
        m_i32: fx.Int32,
        n_i32: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        extra_smem: fx.Int32,
        stream: fx.Stream,
    ):
        _rdna3_w4a16_one_pass(x, qw, ws, off, y, m_i32, n_i32).launch(
            grid=(grid_n, grid_m, 1),
            block=(threads, 1, 1),
            smem=extra_smem,
            stream=stream,
        )

    _builders[key] = (_launch_w4a16_one_pass, static_lds_bytes)
    return _launch_w4a16_one_pass, static_lds_bytes


def _run_dynamic(key: tuple, launch: Callable, tensors: tuple, runtime_args: tuple):
    from flydsl.utils import env as fly_env

    if fly_env.compile.compile_only:
        wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
        for idx in range(len(tensors)):
            wrapped[idx].mark_shape_dynamic(0)
        flyc.compile(launch, *wrapped, *runtime_args)
        return

    compiled = _compiled.get(key)
    if compiled is not None:
        compiled(*tensors, *runtime_args)
        return
    wrapped = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in tensors]
    for idx in range(len(tensors)):
        wrapped[idx].mark_shape_dynamic(0)
    compiled = flyc.compile(launch, *wrapped, *runtime_args)
    if compiled is not None:
        _compiled[key] = compiled


def _prepare_bf16_x(x: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    if x.stride(1) == 1 and (m == 1 or x.stride(0) == k):
        return x.as_strided((m, k), (k, 1))
    return x.contiguous()


def _stream(tensor: torch.Tensor) -> fx.Stream:
    return fx.Stream(torch.cuda.current_stream(tensor.device))


def w4a16_one_pass(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    is_strix: bool = False,
    config: OnePassW4A16Config,
) -> torch.Tensor:
    """Execute 1-pass Wave32 FlyDSL W4A16 drafter GEMM (`1 <= M <= 32`)."""
    m, k = x.shape
    n = ws.shape[0]
    y = x.new_empty((m, n), dtype=torch.bfloat16)
    if m == 0:
        return y
    x = _prepare_bf16_x(x)
    cfg = config
    launch, static_lds = _get_w4a16_launcher(
        k, cfg.waves_m, cfg.waves_n, cfg.kw, cfg.w_hint
    )
    cap_kb = 48 if is_strix else 0
    extra_smem = _strix_extra_smem(static_lds, cap_kb)
    grid_n = (n // 32 + cfg.waves_n - 1) // cfg.waves_n
    grid_m = (m + 16 * cfg.waves_m - 1) // (16 * cfg.waves_m)
    tensors = (
        x.reshape(-1),
        qw.view(-1).view(torch.int32),
        ws.view(-1),
        off.view(-1),
        y.view(-1),
    )
    ckey = (
        "w4a16_1pass",
        x.device,
        k,
        cfg.waves_m,
        cfg.waves_n,
        cfg.kw,
        cfg.w_hint,
    )
    _run_dynamic(ckey, launch, tensors, (m, n, grid_n, grid_m, extra_smem, _stream(x)))
    return y
