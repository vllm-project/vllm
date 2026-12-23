# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx950 grouped GEMM of BF16 activations and NVFP4 expert weights."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled
from vllm.v1.attention.ops.flydsl_kernels.buffer_utils import buffer_view, load_vec

from .activation import _sigmoid_approx, _softcap
from .triton_bmm import ExpertPlan


def is_supported() -> bool:
    """Older FlyDSL releases lack some of the CDNA4 intrinsics we use."""
    return all(
        hasattr(rocdl, op)
        for op in (
            "cvt_pk_f32_fp8",
            "cvt_scalef32_pk_f32_fp4",
            "ds_bpermute",
            "get_buffer_rsrc",
            "mfma_f32_16x16x32_bf16",
            "mfma_f32_32x32x16_bf16",
            "raw_ptr_buffer_load_lds",
            "readfirstlane",
            "s_buffer_load",
            "s_waitcnt",
            "sched_barrier",
        )
    )


@triton.jit
def _make_situ_table(Y, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr):
    bits = tl.program_id(0) * 256 + tl.arange(0, 256)
    x = (bits.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    tl.store(Y + bits, _softcap(x, GATE_CAP) * _sigmoid_approx(x))
    tl.store(Y + 65536 + bits, _softcap(x, UP_CAP))


def situ_table(device: torch.device, gate_cap: float, up_cap: float) -> torch.Tensor:
    """Tabulate both factors of the existing SiTU for every BF16 encoding."""
    table = torch.empty(2 * 65536, device=device, dtype=torch.float32)
    _make_situ_table[(256,)](
        table, gate_cap, up_cap, enable_fp_fusion=False, num_warps=1
    )
    return table


def pack(weight: torch.Tensor) -> None:
    """Pack a weight or its E4M3 scales in place in 16 x 128 MFMA tiles."""
    # Four K steps per tile. A lane reads four bytes (eight weights) per step,
    # and adjacent K lanes share a scale.
    lanes, width = (4, 4) if weight.dtype == torch.uint8 else (2, 1)
    data = weight.view(torch.uint8)
    e, n, _ = data.shape
    tile = data.view(e, n // 16, 16, -1, 4, lanes, width)
    data.copy_(tile.permute(0, 1, 3, 5, 2, 4, 6).contiguous().view_as(data))


def _unpack(packed, scale):
    # The conversion uses only the scale exponent. Apply the full E4M3 scale
    # separately so each product is exact in BF16.
    values = []
    for pair in range(4):
        v = fx.Vector(
            rocdl.cvt_scalef32_pk_f32_fp4(
                T.vec(2, T.f32), packed, fx.Float32(1.0), pair
            )
        )
        values.extend([v[0], v[1]])
    return (fx.Vector.from_elements(values, fx.Float32) * scale).to(fx.BFloat16)


@functools.cache
def _launcher(
    k: int, n: int, tile: int, gather: bool, fused: bool, tiny: bool, tall: bool
):
    # Decode prefetches A in registers. For prefill four waves share
    # 64 or 128 rows, loading them directly into alternating LDS tiles.
    # MFMA32 consumes twice the columns and half the K per instruction.
    shared = tile >= 128
    waves, width = (4, 32) if shared else (1, 16)
    ratio = width // 16
    elems = width * width // 64
    if shared:
        mt, nt = (4 if tall else 2), 2
    else:
        mt, nt = (1, 2) if tile == 16 else (2, 6)
    bm, bn = width * mt, width * nt * waves
    copies = bm // 16
    cache_modifier_b = 2 if tiny else 0
    steps = k // 128
    assert tile % bm == n % bn == k % 128 == 0

    size = bm * 128 * 2

    @fx.struct
    class Shmem:
        a: fx.Array[fx.Int64, size // 8 * 2, 16]

    def load_a(ptr, part, tid, slot, mi, u):
        row = mi * 32 + tid
        col = (tid % 16) ^ (part + 2 * u)
        off = slot * (size // 8) + (row * 16 + col) * 2
        return fx.Vector((ptr + off).load(T.vec(2, T.i64))).bitcast(fx.BFloat16)

    def dma(rsrc, ptr, offs, kk, wave, slot):
        raw = fx.recast_iter(fx.Int8, ptr)
        for j in range(copies):
            loc = slot * size + (wave + j * waves) * 1024
            lp = fx.to_llvm_ptr(raw + fx.Int64(loc))
            rocdl.raw_ptr_buffer_load_lds(
                rsrc, lp, fx.Int32(16), offs[j], kk * 256, fx.Int32(0), 0
            )

    def preload(b, sv, a, wb, offs, kk, lane, part, tid):
        items = []
        # A 32-column fragment spans two 16-column packs. Each half
        # wave reads either the even or odd 16-value K groups of a pack.
        for j in range(nt):
            block = wb + j * ratio * steps + kk
            for half in range(ratio):
                pos = (half * 32 + part * 16 + tid % 16) if shared else lane
                scale = (half * 16 + tid % 16) if shared else (part // 2) * 16 + tid
                items.append(
                    load_vec(
                        b, block * 256 + pos * 4, 4, cache_modifier=cache_modifier_b
                    ).ir_value()
                )
                items.append(sv[block * 32 + scale].ir_value())
        if tile == 16:
            for u in range(4):
                for off in offs:
                    items.append(load_vec(a, off + kk * 128 + u * 32, 8).ir_value())
        return items

    @flyc.kernel
    def nvfp4_mm(
        act: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        mult: fx.Tensor,
        table: fx.Tensor,
        gamma: fx.Tensor,
        index: fx.Tensor,
        tiles: fx.Tensor,
        out: fx.Tensor,
        num: fx.Int32,
    ):
        lane = fx.thread_idx.x % 64
        tid = lane % width
        part = lane // width
        wave = fx.thread_idx.x // 64
        if const_expr(shared):
            # Interleave four neighboring tiles across the eight XCDs.
            ti = fx.block_idx.z * 4 + fx.block_idx.x % 4
            base = ti * tile + fx.block_idx.y * bm
            col = (fx.block_idx.x // 4 * waves + wave) * nt
        else:
            ti = fx.block_idx.y
            base = ti * tile + fx.block_idx.z * bm
            col = fx.block_idx.x * nt
        tv = buffer_view(tiles, fx.Int32)
        total = rocdl.s_buffer_load(fx.get_iter(tv), num * 2)
        end = rocdl.s_buffer_load(fx.get_iter(tv), fx.min(ti, num - 1) + num)
        if (ti < total) & (base < end):
            e = rocdl.s_buffer_load(fx.get_iter(tv), ti)
            a = buffer_view(act, fx.BFloat16, 8)
            b = buffer_view(w, fx.Int32, 4)
            sv = buffer_view(s, fx.Int32)
            cv = buffer_view(out, fx.Int32 if const_expr(fused) else fx.BFloat16)
            ix = buffer_view(index, fx.Int32)
            outer = buffer_view(mult, fx.Float32)[e]
            offs = []
            if const_expr(shared):
                # Each wave transfers groups of 64 chunks of 16
                # bytes to LDS. XOR the low row bits into the column
                # to avoid bank conflicts on the MFMA reads.
                wg = fx.Int32(rocdl.readfirstlane(T.i32, wave.ir_value()))
                ptr = fx.SharedAllocator().allocate(Shmem).peek().a.ptr
                rsrc = rocdl.get_buffer_rsrc(fx.get_iter(a))
                for j in range_constexpr(copies):
                    row = fx.thread_idx.x // 16 + j * waves * 4
                    dst = fx.min(base + row, end - 1)
                    src = ix[dst] if const_expr(gather) else dst
                    offs.append(src * (k * 2) + ((tid % 16) ^ (row % 16)) * 16)
                dma(rsrc, ptr, offs, fx.Int32(0), wg, fx.Int32(0))
            else:
                a_row = lane // 4 if const_expr(not tiny) else tid
                a_part = lane % 4 if const_expr(not tiny) else part
                for m in range_constexpr(mt):
                    row = fx.min(base + m * 16 + a_row, end - 1)
                    src = ix[row] if const_expr(gather) else row
                    offs.append(src * k + a_part * 8)
            wb = (e * (n // 16) + col * ratio + tid // 16) * steps
            init = [
                fx.Vector.filled(elems, 0.0, fx.Float32).ir_value()
                for _ in range(mt * nt)
            ]
            init.extend(preload(b, sv, a, wb, offs, fx.Int32(0), lane, part, tid))
            for idx, state in range(0, steps, 1, init=init):  # type: ignore[call-overload]  # ty: ignore[no-matching-overload, not-iterable]
                kk = fx.Int32(idx)
                accum = [fx.Vector(x) for x in state[: mt * nt]]
                if const_expr(shared):
                    rocdl.sched_barrier(0)
                    rocdl.s_waitcnt(vmcnt=0)
                    gpu.barrier()
                pref = preload(
                    b, sv, a, wb, offs, fx.min(kk + 1, steps - 1), lane, part, tid
                )
                words = []
                scales = []
                for j in range_constexpr(nt * ratio):
                    words.append(fx.Vector(state[mt * nt + 2 * j]))
                    raw = fx.Int32(state[mt * nt + 2 * j + 1])
                    scales.append(
                        [
                            fx.Vector(rocdl.cvt_pk_f32_fp8(T.vec(2, T.f32), raw, h))
                            for h in (False, True)
                        ]
                    )
                for u in range_constexpr(4 * ratio):
                    if const_expr(shared):
                        av = [load_a(ptr, part, tid, kk % 2, mi, u) for mi in range(mt)]
                    elif const_expr(tile == 16):
                        av = [
                            fx.Vector(state[mt * nt + 2 * nt + mt * u + x])
                            for x in range(mt)
                        ]
                    else:
                        av = [load_vec(a, off + kk * 128 + u * 32, 8) for off in offs]
                    if const_expr(not shared and not tiny):
                        # Coalesce A in groups of four lanes, then exchange
                        # registers to restore the 16 + 16 + 16 + 16 layout.
                        fragments = []
                        for m in range_constexpr(mt):
                            raw = av[m].bitcast(fx.Int32)
                            values = [
                                fx.Int32(
                                    rocdl.ds_bpermute(
                                        T.i32, (tid * 4 + part) * 4, raw[p]
                                    )
                                )
                                for p in range(4)
                            ]
                            fragments.append(
                                fx.Vector.from_elements(values, fx.Int32).bitcast(
                                    fx.BFloat16
                                )
                            )
                        av = fragments
                    for j in range_constexpr(nt):
                        col_pack = j * ratio + u % ratio
                        word = u // ratio
                        bv = _unpack(
                            words[col_pack][word], scales[col_pack][word // 2][word % 2]
                        )
                        for m in range_constexpr(mt):
                            p = m * nt + j
                            args = (
                                [bv, av[m], accum[p]]
                                if const_expr(fused)
                                else [av[m], bv, accum[p]]
                            )
                            if const_expr(shared):
                                accum[p] = fx.Vector(
                                    rocdl.mfma_f32_32x32x16_bf16(T.vec(16, T.f32), args)
                                )
                            else:
                                accum[p] = fx.Vector(
                                    rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), args)
                                )
                if const_expr(shared):
                    dma(rsrc, ptr, offs, fx.min(kk + 1, steps - 1), wg, (kk + 1) % 2)
                result = yield [x.ir_value() for x in accum] + pref
            if const_expr(shared):
                rocdl.s_waitcnt(vmcnt=0)
            if const_expr(fused):
                # B x A^T leaves two (gate, up) pairs in each lane.
                # Index the two FP32 tables by the *rounded* BF16 bits.
                lut = buffer_view(table, fx.Float32)
                gw = buffer_view(gamma, fx.Float32)
                for m in range_constexpr(mt):
                    dst = base + m * 16 + tid
                    if dst < end:
                        g = gw[dst]
                        for j in range_constexpr(nt):
                            gateup = (
                                (fx.Vector(result[m * nt + j]) * outer)
                                .to(fx.BFloat16)
                                .bitcast(fx.Int32)
                            )
                            v = []
                            for pair in range_constexpr(2):
                                raw = gateup[pair]
                                gate = lut[raw & 65535]
                                up = lut[65536 + ((raw >> 16) & 65535)]
                                v.append(gate * up * g)
                            y = (
                                fx.Vector.from_elements(v, fx.Float32)
                                .to(fx.BFloat16)
                                .bitcast(fx.Int32)
                            )
                            cv[dst * (n // 4) + (col + j) * 4 + part] = y[0]

            else:
                dst0 = (base + part * 4) * n + col * width + tid
                for m in range_constexpr(mt):
                    for r in range_constexpr(elems):
                        row = m * width + (r // 4) * 8 + r % 4
                        if base + part * 4 + row < end:
                            for j in range_constexpr(nt):
                                value = (fx.Vector(result[m * nt + j]) * outer).to(
                                    fx.BFloat16
                                )
                                cv[dst0 + row * n + j * width] = value[r]

    @flyc.jit
    def launch(
        act: fx.Tensor,
        w: fx.Tensor,
        s: fx.Tensor,
        mult: fx.Tensor,
        table: fx.Tensor,
        gamma: fx.Tensor,
        index: fx.Tensor,
        tiles: fx.Tensor,
        out: fx.Tensor,
        num: fx.Int32,
        stream: fx.Stream,
    ):
        nvfp4_mm(act, w, s, mult, table, gamma, index, tiles, out, num).launch(
            grid=(4 * (n // bn), tile // bm, fx.Int64((num + 3) // 4))
            if const_expr(shared)
            else (n // bn, fx.Int64(num), tile // bm),
            block=(64 * waves, 1, 1),
            stream=stream,
        )

    return launch


def bmm(
    act: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    expert_scale: torch.Tensor,
    tiles: torch.Tensor,
    row_index: torch.Tensor | None,
    plan: ExpertPlan,
    table: torch.Tensor | None = None,
    gamma: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute expert outputs in routed order, optionally applying SiTU."""
    tile, max_ctas = plan.tile, plan.max_ctas
    n = weight.shape[1] // 2 if table is not None else weight.shape[1]
    out = act.new_empty((plan.rows, n))
    assert out.numel() * out.element_size() < 2**32
    _run_compiled(
        _launcher(
            act.shape[1],
            weight.shape[1],
            tile,
            row_index is not None,
            table is not None,
            max_ctas <= 128,
            tile >= 128 and max_ctas > 255,
        ),
        act,
        weight,
        weight_scale.view(torch.uint8),
        expert_scale,
        table if table is not None else expert_scale,
        gamma if gamma is not None else expert_scale,
        row_index if row_index is not None else tiles,
        tiles,
        out,
        max_ctas,
        fx.Stream(torch.cuda.current_stream(act.device).cuda_stream),
    )
    return out
