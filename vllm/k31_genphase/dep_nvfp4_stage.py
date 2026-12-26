# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused PDL CuTe DSL routing + NVFP4 group-16 staging directly into a Kimi K3.1 MegaMoE bucket.

Collapses DeepSeek-V3 one-group top-16 routing (896 experts), BF16->NVFP4 group-16 quantization
(unit global scale, E2M1 packed bytes + E4M3FN linear block scales), symmetric buffer writes,
int64 ID widening, FP32 weight storage, and trailing bucket padding (``topk_idx = -1``,
``topk_weights = 0``) into one PDL-enabled launch feeding ``K31Nvfp4MegaMoEKernel``.
"""

from __future__ import annotations

import functools
import os
import struct
from typing import Any

import torch

IS_CUTLASS_DSL_AVAILABLE = True

_NUM_EXPERTS = 896
_TOP_K = 16
_LATENT_HIDDEN = 3584
_SF_VEC_SIZE = 16
_ROUTE_TOKENS = 8
_NUM_WARPS = 8
_QUANT_ROWS = 2
_QUANT_ROWS_WIDE = 8
_QUANT_WIDE_FROM = 513
_PAD_SLOTS_PER_CTA = 256


def _nvfp4_block_ptx() -> str:
    """PTX for one 16-BF16 block -> 8 packed E2M1 bytes + 1 E4M3FN scale byte (input_scale=1.0)."""
    lines = [
        ".reg .u32 w<8>, r, eb, exp, man, sb, o<2>;",
        ".reg .b16 e;",
        ".reg .b8 q<8>;",
        ".reg .f32 f<16>, amax, t, sf, sub_f, sf_f32, sc, ns, qt;",
        ".reg .pred pe0;",
        "ld.global.v4.b32 {w0, w1, w2, w3}, [$0];",
        "ld.global.v4.b32 {w4, w5, w6, w7}, [$0+16];",
    ]
    for i in range(8):
        lines += [
            f"shl.b32 r, w{i}, 16;",
            f"mov.b32 f{2 * i}, r;",
            f"and.b32 r, w{i}, 0xFFFF0000;",
            f"mov.b32 f{2 * i + 1}, r;",
        ]
    lines.append("abs.f32 amax, f0;")
    for i in range(1, 16):
        lines += [f"abs.f32 t, f{i};", "max.f32 amax, amax, t;"]
    lines += [
        "mul.rn.f32 sf, amax, $3;",
        "max.f32 sf, sf, 0f3B000000;",  # 2^-9, the smallest E4M3 value
        "cvt.rn.satfinite.e4m3x2.f32 e, sf, sf;",
        "cvt.u32.u16 eb, e;",
        "and.b32 eb, eb, 255;",
        "st.global.u8 [$2], eb;",
        # Decode non-negative finite E4M3FN byte eb -> FP32 sf_f32:
        # normal (exp > 0): ((exp + 120) << 23) | (man << 20);
        # subnormal/zero (exp == 0): float(man) * 2^-9 (0x3B000000).
        "shr.b32 exp, eb, 3;",
        "and.b32 exp, exp, 15;",
        "and.b32 man, eb, 7;",
        "add.u32 sb, exp, 120;",
        "shl.b32 sb, sb, 23;",
        "shl.b32 r, man, 20;",
        "or.b32 sb, sb, r;",
        "cvt.rn.f32.u32 sub_f, man;",
        "mul.rn.f32 sub_f, sub_f, 0f3B000000;",
        "mov.b32 sf_f32, sb;",
        "setp.eq.u32 pe0, exp, 0;",
        "selp.f32 sf_f32, sub_f, sf_f32, pe0;",
        "rcp.approx.ftz.f32 sc, sf_f32;",
        "neg.f32 ns, sf_f32;",
    ]
    for i in range(16):
        # f / sf rounded to nearest: one residual step on the reciprocal quotient.
        lines += [
            f"mul.rn.f32 qt, f{i}, sc;",
            f"fma.rn.f32 t, qt, ns, f{i};",
            f"fma.rn.f32 f{i}, t, sc, qt;",
        ]
    for k in range(8):
        lines.append(f"cvt.rn.satfinite.e2m1x2.f32 q{k}, f{2 * k + 1}, f{2 * k};")
    lines += [
        "mov.b32 o0, {q0, q1, q2, q3};",
        "mov.b32 o1, {q4, q5, q6, q7};",
        "st.global.v2.b32 [$1], {o0, o1};",
    ]
    return "{\n" + "\n".join(lines) + "\n}"


_NVFP4_BLOCK_PTX = _nvfp4_block_ptx()


if IS_CUTLASS_DSL_AVAILABLE:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    from cutlass import Float32, Int32, Int64
    from cutlass.cute.runtime import make_ptr
    from cutlass.cutlass_dsl import T, dsl_user_op

    from .route_ptx import _asm, _fv, _lv
    from .route_ptx import (
        _div_rn_f32, _lds_b32, _lds_f32, _renormalize, _sts_b32,
        _unit_scale_fast_path, _warp_inclusive_sum, _warp_sum_f32,
    )
    from .route_tail import (
        _WIDE_BIAS_WORDS,
        _count_ge_u32,
        _count_greater4,
        _f32_bits,
        _lds_b64_or_zero,
        _max_u32,
        _score_bits,
        _shfl_idx_b32,
        _store_candidates,
        _sts_zero16,
        _syncwarp,
        _warp_16th_largest_u32,
        NUM_EXPERTS,
        TOP_K,
        WEIGHTS_FP32,
        RouteWideKernel,
        _griddepcontrol_launch_dependents,
        _griddepcontrol_wait,
        _ld_nc_v4_f32,
        _rcp_approx_ftz,
        _st_global_b32,
        _sts_v4_f32,
    )

    @dsl_user_op
    def _ld_global_i32(addr, *, loc=None, ip=None):
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.global.s32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ld_global_i8_as_i32(addr, *, loc=None, ip=None):
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.global.s8 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _red_global_add_i32(addr, val, *, loc=None, ip=None):
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            "red.relaxed.gpu.global.add.s32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_global_i64(addr, *, loc=None, ip=None):
        return Int64(
            _asm(
                T.i64(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.global.nc.s64 $0, [$1];",
                "=l,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ld_global_nc_i32(addr, *, loc=None, ip=None):
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.global.nc.s32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _nvfp4_quant_block(src, dst, sf_dst, rcp6, *, loc=None, ip=None):
        """NVFP4 (E2M1 x E4M3FN per 16, scale=1.0) quantization of 16 BF16 values."""
        _asm(
            None,
            [
                _lv(src, loc=loc, ip=ip),
                _lv(dst, loc=loc, ip=ip),
                _lv(sf_dst, loc=loc, ip=ip),
                _fv(rcp6, loc=loc, ip=ip),
            ],
            _NVFP4_BLOCK_PTX,
            "l,l,l,f",
            loc=loc,
            ip=ip,
        )

    def _tree_max(keys):
        # Trace-time pairing keeps the 28 unsigned comparisons five levels deep.
        while len(keys) > 1:
            keys = [_max_u32(a, b) for a, b in zip(keys[::2], keys[1::2])] + (
                keys[-1:] if len(keys) % 2 else []
            )
        return keys[0]

    @cute.jit
    def _load_rows(record_addr, unpadded_addr):
        """Leading rows whose expert load this step records."""
        rows = Int32(0)
        if _ld_global_i8_as_i32(record_addr) != Int32(0):
            rows = _ld_global_i32(unpadded_addr)
        return rows

    @cute.jit
    def _physical_slot(slots_addr, load_addr, load_rows, expert, row):
        """Physical slot of a logical expert without replicas (INT64 map), counting
        its load."""
        slot = _ld_global_i32(slots_addr + Int64(expert) * Int64(8))
        if row < load_rows:
            _red_global_add_i32(load_addr + Int64(slot) * Int64(4), Int32(1))
        return slot

    class MegaMoeNvfp4StageKernel(RouteWideKernel):
        """Fused top-16 FP32 routing + NVFP4 group-16 quantization + int64/fp32 tail padding."""

        def __init__(
            self,
            cols: int,
            quant_rows: int = _QUANT_ROWS,
            use_pdl: bool = True,
            padded_ep_size: int = 0,
            cta0_early_pdl: bool = False,
            eplb: bool = False,
            l6_fast: bool = False,
        ) -> None:
            super().__init__(_ROUTE_TOKENS, _NUM_WARPS, use_pdl, WEIGHTS_FP32)
            self.l6_fast = l6_fast
            if l6_fast:
                # One route warp, seven independent 32-group quantization warps.
                self.tokens = 1
                self.cand_words = self.region_slots * 4
                self.topk_words = _WIDE_BIAS_WORDS + self.cand_words + TOP_K * 2
            self.cta0_early_pdl = bool(cta0_early_pdl)
            self.eplb = bool(eplb)
            if cols % _SF_VEC_SIZE:
                raise ValueError(f"cols={cols} must be a multiple of {_SF_VEC_SIZE}")
            self.cols = cols
            self.blocks_per_row = cols // _SF_VEC_SIZE
            self.quant_rows = quant_rows
            self.padded_ep_size = padded_ep_size
            if padded_ep_size:
                self.short_count, full_ranks = divmod(_NUM_EXPERTS, padded_ep_size)
                self.first_short_expert = full_ranks * (self.short_count + 1)

        @cute.jit
        def _select_decode(self, token, lane, logits_addr, bias_addr, scale_bits, scratch, cand, top):
            """Rank up to two pages in one pass. Dense ties use exact arg-max rounds."""
            row = logits_addr + Int64(token) * Int64(NUM_EXPERTS * 4)
            logits = self.load_logits4(row, lane, 7)
            bias = [_ld_nc_v4_f32(bias_addr + Int64((128 * b + 4 * lane) * 4)) for b in range(7)]
            sig = [
                cute.math.tanh(logits[i] * Float32(0.5)) * Float32(0.5) + Float32(0.5)
                for i in range(28)
            ]
            keys = [_score_bits(sig[i] + bias[i // 4][i % 4]) for i in range(28)]
            threshold = _warp_16th_largest_u32(_tree_max(keys), lane)
            count = Int32(0)
            for i in cutlass.range_constexpr(0, 28, 4):
                count = count + _count_ge_u32(keys[i:i + 4], threshold)
            end = _warp_inclusive_sum(count)
            size = _shfl_idx_b32(end, Int32(31))
            expert = Int32(0)
            score = Float32(0.0)
            if size <= self.region_cap:
                # The 16th lane maximum bounds the true cutoff from below. Include
                # all ties, with the original expert ID as the secondary key.
                dst = cand + (end - count) * 16
                for b in cutlass.range_constexpr(7):
                    lo = [Int32(65535 - b * 128 - j) - lane * 4 for j in range(4)]
                    dst = _store_candidates(dst, keys[b*4:b*4+4], lo, sig[b*4:b*4+4], threshold)
                # Round the second page to 8 or 32 slots. The first 32 keys
                # always participate, so keep their loads unconditional.
                if lane >= size:
                    _sts_zero16(cand + lane * 16)
                if size > 32 and lane + 32 >= size:
                    _sts_zero16(cand + (lane + 32) * 16)
                _syncwarp()
                for page in cutlass.range_constexpr(2):
                    if size > page * 32:
                        slot = lane + page * 32
                        key = _lds_b64_or_zero(Int32(1), cand + slot * 16)
                        ranks = [_count_greater4(Int32(0), cand + i * 64, key) for i in range(8)]
                        rank = Int32(0)
                        for i in cutlass.range_constexpr(8):
                            rank = rank + ranks[i]
                        if size > 32:
                            for i in cutlass.range_constexpr(8, 10):
                                rank = rank + _count_greater4(Int32(0), cand + i * 64, key)
                            if size > 40:
                                for i in cutlass.range_constexpr(10, 16):
                                    rank = rank + _count_greater4(Int32(0), cand + i * 64, key)
                        if slot < size and rank < TOP_K:
                            _sts_b32(top + rank * 8, 65535 - (Int32(key) & 0xFFFF))
                            _sts_b32(top + rank * 8 + 4, _lds_b32(cand + slot * 16 + 8))
                _syncwarp()
                if lane < TOP_K:
                    expert = _lds_b32(top + lane * 8)
                    score = _lds_f32(top + lane * 8 + 4)
            else:
                for b in cutlass.range_constexpr(7):
                    # Reload only on dense ties so the common path can drop bias
                    # registers as soon as it has the comparison keys.
                    v = _ld_nc_v4_f32(bias_addr + Int64((128 * b + 4 * lane) * 4))
                    _sts_v4_f32(scratch + b * 512 + lane * 16, v[0], v[1], v[2], v[3])
                _syncwarp()
                expert, score = self.topk_rounds(row, scratch, lane)
            total = _warp_sum_f32(score)
            bits = Int32(0)
            if _unit_scale_fast_path(scale_bits, total) != 0:
                bits = _f32_bits(_div_rn_f32(score, total))
            else:
                bits = _f32_bits(_renormalize(score, total, scale_bits))
            return expert, bits

        @cute.jit
        def __call__(
            self,
            m: Int32,
            capacity: Int32,
            sf_stride: Int32,
            logits_addr: Int64,
            bias_addr: Int64,
            ids_ptr: cute.Pointer,
            vals_addr: Int64,
            scale_bits: Int64,
            x_addr: Int64,
            xq_addr: Int64,
            xsf_addr: Int64,
            real_rows_addr: Int64,
            slots_addr: Int64,
            load_addr: Int64,
            record_addr: Int64,
            unpadded_addr: Int64,
            row_offset: Int32,
            stream: cuda.CUstream,
        ) -> None:
            scratch_words = self.topk_words

            @cute.struct
            class SharedStorage:
                scratch: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, scratch_words], 16]

            self.shared_storage = SharedStorage
            route_ctas = (m + (self.tokens - 1)) // self.tokens
            quant_ctas = (m + (self.quant_rows - 1)) // self.quant_rows
            if cutlass.const_expr(self.l6_fast):
                quant_ctas = Int32(0)
            pad_slots = (capacity - m) * TOP_K
            pad_ctas = (pad_slots + (_PAD_SLOTS_PER_CTA - 1)) // _PAD_SLOTS_PER_CTA
            total_ctas = route_ctas + quant_ctas + pad_ctas
            if total_ctas > 0:
                self.kernel(
                    m,
                    capacity,
                    sf_stride,
                    route_ctas,
                    quant_ctas,
                    logits_addr,
                    bias_addr,
                    ids_ptr,
                    vals_addr,
                    scale_bits,
                    x_addr,
                    xq_addr,
                    xsf_addr,
                    real_rows_addr,
                    slots_addr,
                    load_addr,
                    record_addr,
                    unpadded_addr,
                    row_offset,
                ).launch(
                    grid=(total_ctas, 1, 1),
                    block=(self.threads, 1, 1),
                    smem=self.shared_storage.size_in_bytes(),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )

        @cute.kernel
        def kernel(
            self,
            m: Int32,
            capacity: Int32,
            sf_stride: Int32,
            route_ctas: Int32,
            quant_ctas: Int32,
            logits_addr: Int64,
            bias_addr: Int64,
            ids_ptr: cute.Pointer,
            vals_addr: Int64,
            scale_bits: Int64,
            x_addr: Int64,
            xq_addr: Int64,
            xsf_addr: Int64,
            real_rows_addr: Int64,
            slots_addr: Int64,
            load_addr: Int64,
            record_addr: Int64,
            unpadded_addr: Int64,
            row_offset: Int32,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            cta, _, _ = cute.arch.block_idx()
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane = cute.arch.lane_idx()
            ids_t = cute.make_tensor(ids_ptr, cute.make_layout(capacity * TOP_K))
            live_m = m
            if real_rows_addr != Int64(0):
                rr = _ld_global_i32(real_rows_addr)
                if rr < live_m:
                    live_m = rr
                if live_m < Int32(0):
                    live_m = Int32(0)

            if cta < route_ctas:
                load_rows = Int32(0)
                if cutlass.const_expr(self.eplb):
                    load_rows = _load_rows(record_addr, unpadded_addr)
                storage = utils.SmemAllocator().allocate(self.shared_storage)
                scratch = storage.scratch.data_ptr().toint()
                bias_smem = scratch
                cand_all = bias_smem + _WIDE_BIAS_WORDS * 4
                top_all = cand_all + self.cand_words * 4
                team = warp
                cand_smem = cand_all + team * (self.region_slots * 16)
                top_smem = top_all + team * (TOP_K * 8)
                t_begin = cta * self.tokens
                t_end = t_begin + self.tokens
                if t_end > m:
                    t_end = m
                if cutlass.const_expr(not self.l6_fast):
                    for e4 in cutlass.range(tidx, NUM_EXPERTS // 4, self.threads, unroll=1):
                        v = _ld_nc_v4_f32(bias_addr + Int64(e4 * 16))
                        _sts_v4_f32(bias_smem + e4 * 16, v[0], v[1], v[2], v[3])
                if cutlass.const_expr(self.use_pdl):
                    _griddepcontrol_wait()
                    if cutlass.const_expr(self.cta0_early_pdl):
                        if cta == Int32(0):
                            _griddepcontrol_launch_dependents()
                if cutlass.const_expr(self.l6_fast):
                    if warp != 0 and cta < live_m:
                        blk = tidx - 32
                        elem = Int64(cta) * Int64(self.cols) + Int64(blk * _SF_VEC_SIZE)
                        _nvfp4_quant_block(
                            x_addr + elem * Int64(2),
                            xq_addr + (elem >> Int64(1)),
                            xsf_addr + Int64(cta) * Int64(sf_stride) + Int64(blk),
                            _rcp_approx_ftz(Float32(6.0)),
                        )
                else:
                    cute.arch.barrier()
                for token in cutlass.range(t_begin + team, t_end, self.teams, unroll=1):
                    if token < live_m:
                        if cutlass.const_expr(self.l6_fast):
                            expert, weight_bits = self._select_decode(
                                token, lane, logits_addr, bias_addr, scale_bits, bias_smem, cand_smem, top_smem
                            )
                        else:
                            expert, weight_bits = self.select_token(
                                token, lane, logits_addr, bias_smem, scale_bits, cand_smem, top_smem
                            )
                        if lane < TOP_K:
                            out = token * TOP_K + lane
                            if cutlass.const_expr(self.padded_ep_size != 0):
                                # Each preceding short rank leaves its last slot unused.
                                expert += (
                                    cutlass.max(expert - self.first_short_expert, 0)
                                    // self.short_count
                                )
                            if cutlass.const_expr(self.eplb):
                                expert = _physical_slot(
                                    slots_addr, load_addr, load_rows, expert, row_offset + token
                                )
                            ids_t[out] = ids_t.element_type(expert)
                            _st_global_b32(vals_addr + Int64(out * 4), weight_bits)
                    else:
                        if lane < TOP_K:
                            out = token * TOP_K + lane
                            ids_t[out] = ids_t.element_type(-1)
                            _st_global_b32(vals_addr + Int64(out * 4), Int32(0))
            elif cta < route_ctas + quant_ctas:
                if cutlass.const_expr(self.use_pdl):
                    _griddepcontrol_wait()
                r_begin = (cta - route_ctas) * self.quant_rows
                r_end = r_begin + self.quant_rows
                if r_end > live_m:
                    r_end = live_m
                if r_begin < r_end:
                    n_blocks = (r_end - r_begin) * self.blocks_per_row
                    rcp6 = _rcp_approx_ftz(Float32(6.0))
                    for b in cutlass.range(tidx, n_blocks, self.threads, unroll=1):
                        row = r_begin + b // self.blocks_per_row
                        blk = b - (b // self.blocks_per_row) * self.blocks_per_row
                        elem = Int64(row) * Int64(self.cols) + Int64(blk * _SF_VEC_SIZE)
                        _nvfp4_quant_block(
                            x_addr + elem * Int64(2),
                            xq_addr + (elem >> Int64(1)),
                            xsf_addr + Int64(row) * Int64(sf_stride) + Int64(blk),
                            rcp6,
                        )
            else:
                pad_cta = cta - route_ctas - quant_ctas
                slot = m * TOP_K + pad_cta * _PAD_SLOTS_PER_CTA + tidx
                if slot < capacity * TOP_K:
                    ids_t[slot] = ids_t.element_type(-1)
                    _st_global_b32(vals_addr + Int64(slot * 4), Int32(0))

            if cutlass.const_expr(self.use_pdl):
                if cutlass.const_expr(self.cta0_early_pdl):
                    if cta != Int32(0):
                        _griddepcontrol_launch_dependents()
                else:
                    _griddepcontrol_launch_dependents()

    @functools.cache
    def _compiled_stage(
        cols: int,
        quant_rows: int,
        use_pdl: bool,
        id_type=Int64,
        padded_ep_size: int = 0,
        cta0_early_pdl: bool = False,
        eplb: bool = False,
        l6_fast: bool = False,
    ):
        kernel = MegaMoeNvfp4StageKernel(
            cols,
            quant_rows,
            use_pdl,
            padded_ep_size,
            cta0_early_pdl=cta0_early_pdl,
            eplb=eplb,
            l6_fast=l6_fast,
        )
        dummy = Int64(1 << 20)
        ids_ptr = make_ptr(id_type, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)
        return cute.compile(
            kernel,
            Int32(64),
            Int32(64),
            Int32(cols // _SF_VEC_SIZE),
            dummy,
            dummy,
            ids_ptr,
            dummy,
            Int64(0),
            dummy,
            dummy,
            dummy,
            Int64(0),
            *(Int64(0),) * 4,
            Int32(0),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


def eplb_pointers(state):
    """Kernel arguments of a layer's EPLB state without redundant experts: slot map,
    load counters, record flag and real row count. All are updated in place."""
    slots = state.logical_to_physical_map
    assert slots.shape == (NUM_EXPERTS, 1) and slots.dtype == torch.int64
    assert state.expert_load_view.dtype == torch.int32
    return tuple(
        Int64(t.data_ptr())
        for t in (
            slots,
            state.expert_load_view,
            state.should_record_tensor,
            state.num_unpadded_tokens_tensors[0],
        )
    )


def stage_static(logits, bias, x, bucket):
    m, cols = x.shape
    assert m == bucket.max_tokens and m in (8,16) and cols == 3584
    assert logits.shape == (m, 896) and bias.shape == (896,)
    assert x.dtype == torch.bfloat16 and logits.dtype == bias.dtype == torch.float32
    assert bucket.topk_idx.dtype == torch.int64 and bucket.topk_weights.dtype == torch.float32
    assert bucket.activation.shape == (m,1792) and bucket.activation_sf.shape[1] >= 224
    assert bucket.topk_idx.shape == bucket.topk_weights.shape == (m,16)
    for t in (x,logits,bias,bucket.topk_idx,bucket.topk_weights,bucket.activation,bucket.activation_sf):
        assert t.is_cuda and t.device == x.device and t.is_contiguous() and t.data_ptr()%16 == 0
    compiled = _compiled_stage(cols, _QUANT_ROWS if m < _QUANT_WIDE_FROM else _QUANT_ROWS_WIDE, True, Int64)
    ids_ptr = make_ptr(Int64, bucket.topk_idx.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
    compiled(Int32(m), Int32(m), Int32(bucket.activation_sf.stride(0)),
             Int64(logits.data_ptr()), Int64(bias.data_ptr()), ids_ptr,
             Int64(bucket.topk_weights.data_ptr()), Int64(0x3ff0000000000000),
             Int64(x.data_ptr()), Int64(bucket.activation.data_ptr()), Int64(bucket.activation_sf.data_ptr()),
             Int64(0), *(Int64(0),) * 4, Int32(0), cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
