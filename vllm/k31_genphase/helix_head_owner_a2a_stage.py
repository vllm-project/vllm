# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TLLM_K31_HELIX_OWNER_A2A_STAGE=1: 1-Launch Fused MoeHeadOwnerA2A + RouteWide Top-16 + WP896 Slot/Hist + In-Register NVFP4 Stage.

Eliminates all 92x MegaMoeNvfp4StageKernel launches AND eliminates the full HBM round-trip of
logits_own [M_own, 896] FP32 and latent_own [M_own, 3584] BF16:
  - Grid = (m_own + 1, 1, 1), Block = (256, 1, 1) (<= 33 CTAs for M_group <= 256, co-resident
    with the priority=-1 MoeShared stream).
  - Each peer sends 112 FP32 logits (28 16B vecs) + 448 BF16 latents (56 16B vecs = 28 exact 16-BF16
    NVFP4 blocks, 0 cross-peer boundary!).
  - Phase 1: push all remote unicast slices; store own router slice straight into SMEM logits_smem[896]
    and quantize own 28 latent blocks directly from registers into bucket.activation / bucket.activation_sf.
  - Phase 2: poll remote router vectors straight into SMEM logits_smem[896]; poll pairs of remote latent
    vectors into registers and quantize directly to NVFP4 (100% bit-identical PTX to dep_nvfp4_stage.py).
  - Phase 3: Warp 0 runs exact RouteWideKernel.select_token reading logits from SMEM + optional wp_desc
    (slot_map[896] + live-row atomic hist); CTA 0 warps 1+ pad trailing [m_own..capacity] slots.
  - Phase 4: re-arm previous dirty Lamport buffer.
"""

from __future__ import annotations

import functools
import os
import struct
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_ptr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from . import lamport_ar as _lam
from .lamport_allgather import (
    sanitize_f32,
)
from .route_ptx import (
    _asm,
    _fv,
    _iv,
    _lv,
)
from .route_ptx import (
    _div_rn_f32,
    _lds_b32,
    _renormalize,
    _sts_b32,
    _unit_scale_fast_path,
    _warp_inclusive_sum,
    _warp_sum_f32,
)
from .route_tail import (
    _CAND_BYTES,
    _WIDE_BIAS_WORDS,
    NUM_EXPERTS,
    TOP_K,
    WEIGHTS_FP32,
    RouteWideKernel,
    _count_ge_u32,
    _count_greater4,
    _f32_bits,
    _lds_b64_or_zero,
    _lds_f32,
    _lds_v4_f32,
    _ld_nc_v4_f32,
    _max_u32,
    _rcp_approx_ftz,
    _redux_max_u32,
    _redux_min_u32,
    _score_bits,
    _shfl_idx_b32,
    _shfl_idx_f32,
    _st_global_b32,
    _store_candidates,
    _sts_v4_f32,
    _sts_zero16,
    _syncwarp,
    _warp_16th_largest_u32,
)
from . import (
    moe_head_shard as _mhs,
)
from .dep_nvfp4_stage import (
    _ld_global_i8_as_i32,
    _ld_global_i32,
    _ld_global_i64,
    _ld_global_nc_i32,
    _red_global_add_i32,
)

ROUTER_ROWS = 896
LATENT_ROWS = 3584
_SF_VEC_SIZE = 16
_BLOCKS_PER_ROW = LATENT_ROWS // _SF_VEC_SIZE  # 224
_THREADS = 256
_NUM_WARPS = 8

#: Stage4W phase probes (benchmark harness only): device address of an int64 buffer
#: [(m_own + 1) * _PROBE_EVENTS * 2] (globaltimer ns, clock64) per CTA and event; 0 = off (no code emitted).
_PROBE = {"addr": 0}
_PROBE_EVENTS = 12

#: AM02 split-push stage layout (see helix_split_push).
_SP_TOK = 16


@dsl_user_op
def _rd_u64(reg, *, loc=None, ip=None):
    return Int64(
        llvm.inline_asm(
            T.i64(), [], f"mov.u64 $0, %{reg};", "=l",
            has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )


@dsl_user_op
def _st_u64(addr, v, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [Int64(addr).ir_value(loc=loc, ip=ip), Int64(v).ir_value(loc=loc, ip=ip)],
        "st.global.u64 [$0], $1;", "l,l",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


def _probe(base: int, bidx, ev: int):
    a = Int64(base) + Int64(bidx) * Int64(_PROBE_EVENTS * 16) + Int64(ev * 16)
    _st_u64(a, _rd_u64("globaltimer"))
    _st_u64(a + Int64(8), _rd_u64("clock64"))


def _nvfp4_regs_ptx() -> str:
    """Bit-identical to dep_nvfp4_stage._nvfp4_block_ptx(), consuming 8 BF16x2 u32 words in registers."""
    lines = [
        ".reg .u32 r, eb, exp, man, sb, o<2>;",
        ".reg .b16 e;",
        ".reg .b8 q<8>;",
        ".reg .f32 f<16>, amax, t, sf, sub_f, sf_f32, sc, ns, qt;",
        ".reg .pred pe0;",
    ]
    for i in range(8):
        reg_arg = f"${i}"
        lines += [
            f"shl.b32 r, {reg_arg}, 16;",
            f"mov.b32 f{2 * i}, r;",
            f"and.b32 r, {reg_arg}, 0xFFFF0000;",
            f"mov.b32 f{2 * i + 1}, r;",
        ]
    lines.append("abs.f32 amax, f0;")
    for i in range(1, 16):
        lines += [f"abs.f32 t, f{i};", "max.f32 amax, amax, t;"]
    lines += [
        "mul.rn.f32 sf, amax, $10;",
        "max.f32 sf, sf, 0f3B000000;",  # 2^-9, the smallest E4M3 value
        "cvt.rn.satfinite.e4m3x2.f32 e, sf, sf;",
        "cvt.u32.u16 eb, e;",
        "and.b32 eb, eb, 255;",
        "st.global.u8 [$9], eb;",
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
        "st.global.v2.b32 [$8], {o0, o1};",
    ]
    return "{\n" + "\n".join(lines) + "\n}"


_NVFP4_REGS_PTX = _nvfp4_regs_ptx()


@dsl_user_op
def _nvfp4_quant_regs(w0, w1, w2, w3, w4, w5, w6, w7, dst, sf_dst, rcp6, *, loc=None, ip=None):
    _asm(
        None,
        [
            _iv(w0, loc=loc, ip=ip),
            _iv(w1, loc=loc, ip=ip),
            _iv(w2, loc=loc, ip=ip),
            _iv(w3, loc=loc, ip=ip),
            _iv(w4, loc=loc, ip=ip),
            _iv(w5, loc=loc, ip=ip),
            _iv(w6, loc=loc, ip=ip),
            _iv(w7, loc=loc, ip=ip),
            _lv(dst, loc=loc, ip=ip),
            _lv(sf_dst, loc=loc, ip=ip),
            _fv(rcp6, loc=loc, ip=ip),
        ],
        _NVFP4_REGS_PTX,
        "r,r,r,r,r,r,r,r,l,l,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_v4_b32(smem_addr, w0, w1, w2, w3, *, loc=None, ip=None):
    _asm(
        None,
        [
            _iv(smem_addr, loc=loc, ip=ip),
            _iv(w0, loc=loc, ip=ip),
            _iv(w1, loc=loc, ip=ip),
            _iv(w2, loc=loc, ip=ip),
            _iv(w3, loc=loc, ip=ip),
        ],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_i32(smem_addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(smem_addr, loc=loc, ip=ip)],
            "ld.shared.s32 $0, [$1];",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


class MoeHeadOwnerA2AStageKernel(RouteWideKernel):
    """1-Launch fused OwnerA2A + RouteWide Top-16 (SMEM) + WP896 + Register-Direct NVFP4 Stage."""

    def __init__(
        self,
        world: int,
        router_pad: int,
        latent_pad: int,
        use_pdl: bool,
        router_planes: int = 1,
        latent_planes: int = 1,
        wp_fused: bool = False,
    ):
        # 1 warp routes 1 token per CTA; keep 8 warps total (256 threads) for A2A + quant
        super().__init__(8, _NUM_WARPS, use_pdl, WEIGHTS_FP32)
        if world != 8:
            raise ValueError(f"MoeHeadOwnerA2AStageKernel currently specializes world=8, got {world}")
        self.W = world
        self.router_planes = router_planes
        self.latent_planes = latent_planes
        self.rw = ROUTER_ROWS // world       # 112
        self.lw = LATENT_ROWS // world       # 448
        self.rv = self.rw // 4               # 28 16B router vecs per peer
        self.lv = self.lw // 8               # 56 16B latent vecs per peer (= 28 NVFP4 blocks!)
        self.lb = self.lw // _SF_VEC_SIZE    # 28 NVFP4 blocks per peer
        self.own_vecs = self.rv + self.lv    # 84 16B vecs per peer
        self.vecs = world * self.own_vecs    # 672 16B vecs per row
        self.router_pad = router_pad
        self.latent_pad = latent_pad
        self.wp_fused = bool(wp_fused)

    def load_logits(self, row: Int64, g: Int32, stride: int, n: int):
        """Read logits directly from CTA-local SMEM (row holds Int64(logits_smem))."""
        base = Int32(row)
        return [_lds_f32(base + Int32((s * stride + g) * 4)) for s in range(n)]

    def load_logits4(self, row: Int64, lane: Int32, n: int):
        """Read 4-wide logits directly from CTA-local SMEM (row holds Int64(logits_smem)),
        for the exact topk_rounds fallback when >64 candidates tie/overflow."""
        base = Int32(row)
        logit = []
        for blk in range(n):
            logit.extend(_lds_v4_f32(base + Int32((blk * 128 + lane * 4) * 4)))
        return logit

    @cute.jit
    def own_router_vec(self, router_in: Int64, tok: Int32, j: Int32, m_group: Int32):
        plane = Int64(m_group) * self.router_pad * 4
        src = router_in + (Int64(tok) * self.router_pad + Int64(j * 4)) * 4
        w = _lam.ld_v4(src)
        acc = [w[0], w[1], w[2], w[3]]
        for z in cutlass.range_constexpr(1, self.router_planes):
            p = _lam.ld_v4(src + plane * z)
            acc = [_mhs._add_f32_words(acc[e], p[e]) for e in range(4)]
        return [sanitize_f32(acc[e]) for e in range(4)]

    @cute.jit
    def own_latent_vec(self, latent_in: Int64, tok: Int32, v: Int32, m_group: Int32):
        if cutlass.const_expr(self.latent_planes == 1):
            w = _lam.ld_v4(latent_in + (Int64(tok) * self.latent_pad + Int64(v * 8)) * 2)
            return [sanitize_f32(w[e]) for e in range(4)]
        plane = Int64(m_group) * self.latent_pad * 4
        src = latent_in + (Int64(tok) * self.latent_pad + Int64(v * 8)) * 4
        a = _lam.ld_v4(src)
        b = _lam.ld_v4(src + Int64(16))
        acc = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
        for z in cutlass.range_constexpr(1, self.latent_planes):
            pa = _lam.ld_v4(src + plane * z)
            pb = _lam.ld_v4(src + plane * z + Int64(16))
            nxt = [pa[0], pa[1], pa[2], pa[3], pb[0], pb[1], pb[2], pb[3]]
            acc = [_mhs._add_f32_words(acc[e], nxt[e]) for e in range(8)]
        o0 = _mhs._bf16x2_of_f32_words(acc[0], acc[1])
        o1 = _mhs._bf16x2_of_f32_words(acc[2], acc[3])
        o2 = _mhs._bf16x2_of_f32_words(acc[4], acc[5])
        o3 = _mhs._bf16x2_of_f32_words(acc[6], acc[7])
        return [sanitize_f32(o0), sanitize_f32(o1), sanitize_f32(o2), sanitize_f32(o3)]

    @cute.jit
    def __call__(
        self,
        router_in: Int64,
        latent_in: Int64,
        uc_local: Int64,
        peer_ptrs: Int64,
        flags: Int64,
        bias_addr: Int64,
        ids_ptr: cute.Pointer,
        vals_addr: Int64,
        scale_bits: Int64,
        xq_addr: Int64,
        xsf_addr: Int64,
        real_rows_addr: Int64,
        wp_desc_addr: Int64,
        m_group: Int32,
        m_own: Int32,
        capacity: Int32,
        sf_stride: Int32,
        rank: Int32,
        wp_row_offset: Int32,
        stream: cuda.CUstream,
    ):
        # Single-team cand + top + bias[896] + logits[896] (~12 KiB SMEM!)
        cand_words = self.region_slots * 4  # 68 * 4 = 272 u32 words (1 team = warp 0!)
        top_words = TOP_K * 2               # 32 u32 words
        total_words = _WIDE_BIAS_WORDS + NUM_EXPERTS + cand_words + top_words

        @cute.struct
        class SharedStorage:
            scratch: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, total_words], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            router_in,
            latent_in,
            uc_local,
            peer_ptrs,
            flags,
            bias_addr,
            ids_ptr,
            vals_addr,
            scale_bits,
            xq_addr,
            xsf_addr,
            real_rows_addr,
            wp_desc_addr,
            m_group,
            m_own,
            capacity,
            sf_stride,
            rank,
            wp_row_offset,
        ).launch(
            grid=(m_own + Int32(1), 1, 1),
            block=(_THREADS, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        router_in: Int64,
        latent_in: Int64,
        uc_local: Int64,
        peer_ptrs: Int64,
        flags: Int64,
        bias_addr: Int64,
        ids_ptr: cute.Pointer,
        vals_addr: Int64,
        scale_bits: Int64,
        xq_addr: Int64,
        xsf_addr: Int64,
        real_rows_addr: Int64,
        wp_desc_addr: Int64,
        m_group: Int32,
        m_own: Int32,
        capacity: Int32,
        sf_stride: Int32,
        rank: Int32,
        wp_row_offset: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        arrivals = _lam.arrivals_addr(flags)
        row_bytes = self.vecs * 16

        if cutlass.const_expr(self.use_pdl):
            _lam.griddepcontrol_wait()

        if bidx == m_own:
            if tidx == 0:
                cur, _, nbytes, _, _, _, _, _ = _lam.lamport_state(flags)
                arrived = _lam.ld_acquire_u32(arrivals)
                while arrived < m_own:
                    arrived = _lam.ld_acquire_u32(arrivals)
                _lam.st_v4(flags, (cur + 1) % _lam.NUM_BUFFERS, cur, nbytes, Int32(1))
                _lam.st_v4(flags + Int64(16), m_own * row_bytes, Int32(0), Int32(0), Int32(0))
                _lam.st_u32(arrivals, Int32(0))
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_launch_dependents()
        else:
            local_t = bidx
            storage = utils.SmemAllocator().allocate(self.shared_storage)
            scratch = storage.scratch.data_ptr().toint()
            bias_smem = scratch
            logits_smem = bias_smem + _WIDE_BIAS_WORDS * 4
            cand_smem = logits_smem + NUM_EXPERTS * 4
            top_smem = cand_smem + self.region_slots * 16

            cur, dirty, nbytes, dstages, c0, c1, c2, c3 = _lam.lamport_state(flags)
            # Note: Do NOT launch PDL dependents until Stage outputs are written!
            if tidx < NUM_EXPERTS // 4:
                bv = _ld_nc_v4_f32(bias_addr + Int64(tidx * 16))
                _sts_v4_f32(bias_smem + tidx * 16, bv[0], bv[1], bv[2], bv[3])

            cute.arch.barrier()
            if tidx == 0:
                _lam.red_release_add(arrivals, Int32(1))

            live_m = m_own
            if real_rows_addr != Int64(0):
                rr = _ld_global_i32(real_rows_addr)
                if rr < live_m:
                    live_m = rr
                if live_m < Int32(0):
                    live_m = Int32(0)

            rcp6 = _rcp_approx_ftz(Float32(6.0))
            ids_t = cute.make_tensor(ids_ptr, cute.make_layout(capacity * TOP_K))
            row_xq = xq_addr + Int64(local_t) * Int64(LATENT_ROWS // 2)
            row_xsf = xsf_addr + Int64(local_t) * Int64(sf_stride)

            # Phase 1: Push ALL remote unicast slices BEFORE any polling (0 deadlock!).
            # 1a) Router vectors: 224 total (8 peers x 28 vecs) -> single pass over tidx < 224!
            if tidx < 224:
                q = tidx // 28
                j = tidx - q * 28
                src_tok = q * m_own + local_t
                s = self.own_router_vec(router_in, src_tok, j, m_group)
                if q == rank:
                    _sts_v4_b32(logits_smem + (rank * 28 + j) * 16, s[0], s[1], s[2], s[3])
                else:
                    peer_uc = _lam.ld_nc_u64(peer_ptrs + Int64(q) * Int64(8))
                    push_off = Int64(local_t) * row_bytes + Int64(rank * self.own_vecs + j) * 16
                    _lam.st_v4(
                        _lam.stage_addr(peer_uc, cur, Int32(0), 1, nbytes) + push_off,
                        s[0], s[1], s[2], s[3],
                    )

            # 1b) Latent vectors: 224 NVFP4 blocks (8 peers x 28 blocks = 448 16B vecs)
            if tidx < 224:
                q = tidx // 28
                b = tidx - q * 28
                src_tok = q * m_own + local_t
                v0 = b * 2
                v1 = v0 + 1
                la = self.own_latent_vec(latent_in, src_tok, v0, m_group)
                lb = self.own_latent_vec(latent_in, src_tok, v1, m_group)
                if q == rank:
                    if local_t < live_m:
                        blk = rank * 28 + b
                        _nvfp4_quant_regs(
                            la[0], la[1], la[2], la[3],
                            lb[0], lb[1], lb[2], lb[3],
                            row_xq + Int64(blk * 8),
                            row_xsf + Int64(blk),
                            rcp6,
                        )
                else:
                    peer_uc = _lam.ld_nc_u64(peer_ptrs + Int64(q) * Int64(8))
                    base_dst = _lam.stage_addr(peer_uc, cur, Int32(0), 1, nbytes) + Int64(local_t) * row_bytes
                    off0 = Int64(rank * self.own_vecs + 28 + v0) * 16
                    _lam.st_v4(base_dst + off0, la[0], la[1], la[2], la[3])
                    _lam.st_v4(base_dst + off0 + Int64(16), lb[0], lb[1], lb[2], lb[3])

            # Phase 2: Poll remote router + latent slices for row local_t!
            local_stage = _lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes) + Int64(local_t) * row_bytes
            if tidx < 224:
                q = tidx // 28
                j = tidx - q * 28
                if q != rank:
                    recv_r = Int64(q * self.own_vecs + j) * 16
                    rr_v = _lam.poll_v4(local_stage + recv_r)
                    _sts_v4_b32(logits_smem + (q * 28 + j) * 16, rr_v[0], rr_v[1], rr_v[2], rr_v[3])

            if tidx < 224:
                q = tidx // 28
                b = tidx - q * 28
                if q != rank:
                    recv_l = Int64(q * self.own_vecs + 28 + b * 2) * 16
                    ra = _lam.poll_v4(local_stage + recv_l)
                    rb = _lam.poll_v4(local_stage + recv_l + Int64(16))
                    if local_t < live_m:
                        blk = q * 28 + b
                        _nvfp4_quant_regs(
                            ra[0], ra[1], ra[2], ra[3],
                            rb[0], rb[1], rb[2], rb[3],
                            row_xq + Int64(blk * 8),
                            row_xsf + Int64(blk),
                            rcp6,
                        )

            cute.arch.barrier()

            # Phase 3: Warp 0 routes row local_t straight from logits_smem[896] + wp_desc!
            if warp == 0:
                if local_t < live_m:
                    expert, weight_bits = self.select_token(
                        Int32(0),
                        lane,
                        Int64(logits_smem),
                        bias_smem,
                        scale_bits,
                        cand_smem,
                        top_smem,
                    )
                    if lane < TOP_K:
                        out = local_t * TOP_K + lane
                        if cutlass.const_expr(self.wp_fused):
                            wp_flag_p = _ld_global_i64(wp_desc_addr + Int64(16))
                            if wp_flag_p != Int64(0):
                                if _ld_global_i32(wp_flag_p) != Int32(0):
                                    g_row = wp_row_offset + local_t
                                    wp_bnd = _ld_global_i32(_ld_global_i64(wp_desc_addr + Int64(24)))
                                    ok = Int32(1)
                                    if wp_bnd >= Int32(0) and g_row >= wp_bnd:
                                        ok = Int32(0)
                                    if ok != Int32(0):
                                        wp_msk = _ld_global_i64(wp_desc_addr + Int64(32))
                                        if wp_msk != Int64(0):
                                            wp_mlen = Int32(_ld_global_i64(wp_desc_addr + Int64(40)))
                                            if g_row >= wp_mlen or _ld_global_i8_as_i32(wp_msk + Int64(g_row)) == Int32(0):
                                                ok = Int32(0)
                                    if ok != Int32(0):
                                        win_lg = _lds_i32(logits_smem + expert * 4)
                                        if (win_lg & Int32(0x7FFFFFFF)) != Int32(0):
                                            _red_global_add_i32(
                                                _ld_global_i64(wp_desc_addr + Int64(8)) + Int64(expert * 4),
                                                Int32(1),
                                            )
                            smap_p = _ld_global_i64(wp_desc_addr)
                            if smap_p != Int64(0):
                                # Supports both flat slot_map and L6 S=1024 replicated (copies = meta >> 16)
                                meta = _ld_global_nc_i32(smap_p + Int64(expert * 4))
                                copies = meta >> Int32(16)
                                if copies != Int32(0):
                                    start = meta & Int32(0xFFFF)
                                    g_row_u = Uint32(local_t + wp_row_offset)
                                    h_u = (g_row_u * Uint32(0x9E3779B1)) >> Uint32(16)
                                    j_i = Int32(h_u % Uint32(copies))
                                    expert = _ld_global_nc_i32(
                                        smap_p + Int64((NUM_EXPERTS + start + j_i) * 4)
                                    )
                                else:
                                    expert = meta
                        ids_t[out] = ids_t.element_type(expert)
                        _st_global_b32(vals_addr + Int64(out * 4), weight_bits)
                else:
                    if lane < TOP_K:
                        out = local_t * TOP_K + lane
                        ids_t[out] = ids_t.element_type(-1)
                        _st_global_b32(vals_addr + Int64(out * 4), Int32(0))
            elif bidx == 0:
                # Warps 1..7 on CTA 0 write trailing capacity pad slots [m_own*16 .. capacity*16)
                pad_tid = tidx - Int32(32)
                pad_stride = Int32(_THREADS - 32)
                tot_pad = (capacity - m_own) * TOP_K
                for ps in cutlass.range(pad_tid, tot_pad, pad_stride, unroll=1):
                    slot = m_own * TOP_K + ps
                    ids_t[slot] = ids_t.element_type(-1)
                    _st_global_b32(vals_addr + Int64(slot * 4), Int32(0))

            # Phase 4: Re-arm previous dirty Lamport buffer
            _lam.clear_dirty_stages(
                uc_local,
                dirty,
                nbytes,
                dstages,
                c0, c1, c2, c3,
                bidx * _THREADS + tidx,
                m_own * _THREADS,
            )

            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_launch_dependents()



@dsl_user_op
def _bar_sync_w03(*, loc=None, ip=None):
    """Synchronize only Warps 0..3 (128 threads) on named barrier 1 without stalling Warps 4..7."""
    _asm(None, [], "bar.sync 1, 128;", "", loc=loc, ip=ip)


@dsl_user_op
def _sts_cand16(addr, lo, hi, sig_f, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(lo, loc=loc, ip=ip), _iv(hi, loc=loc, ip=ip), _fv(sig_f, loc=loc, ip=ip)],
        "{\n.reg .b32 sb;\nmov.b32 sb, $3;\nst.shared.v4.b32 [$0], {$1, $2, sb, 0};\n}",
        "r,r,r,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _u32_gt(a, b, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(a, loc=loc, ip=ip), _iv(b, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.gt.u32 p, $1, $2;\nselp.u32 $0, 1, 0, p;\n}",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


class MoeHeadOwnerA2AStage4WKernel(MoeHeadOwnerA2AStageKernel):
    """TLLM_K31_KJ12_ROUTE_OPT=1:
    Bit-exact 4-warp parallel Top-16 routing (Warps 0..3, 7 slots/lane instead of 28)
    fully overlapped with Warps 4..7 polling & NVFP4-quantizing the 224 latent blocks
    and clearing the dirty Lamport buffer. Also includes L6's S=1024 copies=meta>>16 decode.
    """

    probe_addr = 0
    p1_reorder = False
    wp_hoist = False
    split_push = False
    early_bias = False

    @cute.jit
    def _p1_fetch(self, router_in: Int64, latent_in: Int64, tok: Int32, j: Int32, m_group: Int32):
        """KJ19b-2: own router vector j and latent vectors 2j, 2j+1 of row tok, every plane load issued first;
        the sums, rounding and sanitizing of own_router_vec / own_latent_vec, in their order."""
        rplane = Int64(m_group) * self.router_pad * 4
        rsrc = router_in + (Int64(tok) * self.router_pad + Int64(j * 4)) * 4
        rw = [_lam.ld_v4(rsrc + rplane * z) for z in range(self.router_planes)]
        if cutlass.const_expr(self.latent_planes == 1):
            lsrc1 = latent_in + (Int64(tok) * self.latent_pad + Int64(j * 16)) * 2
            l0 = _lam.ld_v4(lsrc1)
            l1 = _lam.ld_v4(lsrc1 + Int64(16))
            acc = [rw[0][0], rw[0][1], rw[0][2], rw[0][3]]
            for z in cutlass.range_constexpr(1, self.router_planes):
                acc = [_mhs._add_f32_words(acc[e], rw[z][e]) for e in range(4)]
            s = [sanitize_f32(acc[e]) for e in range(4)]
            la = [sanitize_f32(l0[e]) for e in range(4)]
            lb = [sanitize_f32(l1[e]) for e in range(4)]
            return s, la, lb
        else:
            lplane = Int64(m_group) * self.latent_pad * 4
            lsrc = latent_in + (Int64(tok) * self.latent_pad + Int64(j * 16)) * 4
            lw = [[_lam.ld_v4(lsrc + lplane * z + Int64(16 * k)) for k in range(4)]
                  for z in range(self.latent_planes)]
            acc = [rw[0][0], rw[0][1], rw[0][2], rw[0][3]]
            for z in cutlass.range_constexpr(1, self.router_planes):
                acc = [_mhs._add_f32_words(acc[e], rw[z][e]) for e in range(4)]
            s = [sanitize_f32(acc[e]) for e in range(4)]
            outs = []
            for h in cutlass.range_constexpr(2):
                a = lw[0][2 * h]
                b = lw[0][2 * h + 1]
                acc8 = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
                for z in cutlass.range_constexpr(1, self.latent_planes):
                    pa = lw[z][2 * h]
                    pb = lw[z][2 * h + 1]
                    nxt = [pa[0], pa[1], pa[2], pa[3], pb[0], pb[1], pb[2], pb[3]]
                    acc8 = [_mhs._add_f32_words(acc8[e], nxt[e]) for e in range(8)]
                o0 = _mhs._bf16x2_of_f32_words(acc8[0], acc8[1])
                o1 = _mhs._bf16x2_of_f32_words(acc8[2], acc8[3])
                o2 = _mhs._bf16x2_of_f32_words(acc8[4], acc8[5])
                o3 = _mhs._bf16x2_of_f32_words(acc8[6], acc8[7])
                outs.append([sanitize_f32(o0), sanitize_f32(o1), sanitize_f32(o2), sanitize_f32(o3)])
            return s, outs[0], outs[1]

    @cute.jit
    def _warp_top16_7slots(
        self,
        w: Int32,
        lane: Int32,
        logits_smem: Int32,
        bias_smem: Int32,
        cand_smem_w: Int32,
        merge_smem: Int32,
    ):
        # Warp w in {0,1,2,3} owns 224 experts: e = (w*7 + s)*32 + lane, s=0..6
        base_e = w * Int32(224)
        logit = [_lds_f32(logits_smem + (base_e + s * 32 + lane) * 4) for s in range(7)]
        bias = [_lds_f32(bias_smem + (base_e + s * 32 + lane) * 4) for s in range(7)]
        sig = [cute.math.tanh(logit[s] * Float32(0.5)) * Float32(0.5) + Float32(0.5) for s in range(7)]
        his = [_score_bits(sig[s] + bias[s]) for s in range(7)]
        lane_max = his[0]
        for s in cutlass.range_constexpr(1, 7):
            lane_max = _max_u32(lane_max, his[s])
        threshold = _warp_16th_largest_u32(lane_max, lane)
        count = _count_ge_u32(his[0:4], threshold) + _count_ge_u32(his[4:7], threshold)
        inclusive = _warp_inclusive_sum(count)
        num_mine = _shfl_idx_b32(inclusive, Int32(31))
        cap = Int32(64)
        if num_mine <= cap:
            los = [Int32(65535) - (base_e + s * 32 + lane) for s in range(7)]
            dst = cand_smem_w + (inclusive - count) * _CAND_BYTES
            dst = _store_candidates(dst, his[0:4], los[0:4], sig[0:4], threshold)
            dst = _store_candidates(dst, his[4:7], los[4:7], sig[4:7], threshold)
            if lane < 4:
                _sts_zero16(cand_smem_w + (num_mine + lane) * _CAND_BYTES)
            _syncwarp()
            for c0 in cutlass.range_constexpr(2):
                c = lane + c0 * 32
                valid = Int32(0)
                if c < num_mine:
                    valid = Int32(1)
                key = _lds_b64_or_zero(valid, cand_smem_w + c * _CAND_BYTES)
                r = Int32(0)
                limit = num_mine
                if cutlass.const_expr(c0 > 0):
                    if num_mine <= Int32(32):
                        limit = Int32(0)
                for o in cutlass.range(0, limit, 4, unroll=1):
                    r = _count_greater4(r, cand_smem_w + o * _CAND_BYTES, key)
                if valid != 0 and r < TOP_K:
                    lo_k = _lds_b32(cand_smem_w + c * _CAND_BYTES)
                    hi_k = _lds_b32(cand_smem_w + c * _CAND_BYTES + 4)
                    sg_k = _lds_f32(cand_smem_w + c * _CAND_BYTES + 8)
                    _sts_cand16(merge_smem + (w * TOP_K + r) * _CAND_BYTES, lo_k, hi_k, sg_k)
        else:
            # Exact 16-round argmax fallback on 7 slots (bit-exact on any tie pattern!)
            removed = Int32(0)
            for r in cutlass.range_constexpr(TOP_K):
                has_cand = Int32(0)
                best_hi = Int32(0)
                best_s = Int32(0)
                best_sig = Float32(0.0)
                for s in cutlass.range_constexpr(7):
                    if (removed & (Int32(1) << s)) == Int32(0):
                        if has_cand == Int32(0) or _u32_gt(his[s], best_hi) != Int32(0):
                            has_cand = Int32(1)
                            best_hi = his[s]
                            best_s = Int32(s)
                            best_sig = sig[s]
                top_hi = _redux_max_u32(best_hi)
                cand_e = Int32(0xFFFF)
                if has_cand != Int32(0) and best_hi == top_hi:
                    cand_e = base_e + best_s * 32 + lane
                winner = _redux_min_u32(cand_e)
                owner = (winner - base_e) & Int32(31)
                if lane == owner:
                    removed = removed | (Int32(1) << best_s)
                win_sig = _shfl_idx_f32(best_sig, owner)
                if lane == r:
                    _sts_cand16(
                        merge_smem + (w * TOP_K + r) * _CAND_BYTES,
                        Int32(65535) - winner,
                        top_hi,
                        win_sig,
                    )

    @cute.jit
    def __call__(
        self,
        router_in: Int64, latent_in: Int64, uc_local: Int64, peer_ptrs: Int64, flags: Int64,
        bias_addr: Int64, ids_ptr: cute.Pointer, vals_addr: Int64, scale_bits: Int64,
        xq_addr: Int64, xsf_addr: Int64, real_rows_addr: Int64, wp_desc_addr: Int64,
        m_group: Int32, m_own: Int32, capacity: Int32, sf_stride: Int32,
        rank: Int32, wp_row_offset: Int32, stream: cuda.CUstream,
    ):
        # 4 warps x 68 cand slots (272*4 u32) + 64 merge slots (64*4 u32) + top (32 u32)
        cand_words = 4 * 68 * 4
        merge_words = 64 * 4
        top_words = TOP_K * 2
        total_words = _WIDE_BIAS_WORDS + NUM_EXPERTS + cand_words + merge_words + top_words
        if cutlass.const_expr(self.wp_hoist and self.wp_fused):
            total_words += 8 + NUM_EXPERTS  # AM04: [ok, hist lo/hi, smap lo/hi, pad] + slot-map meta

        @cute.struct
        class SharedStorage:
            scratch: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, total_words], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            router_in, latent_in, uc_local, peer_ptrs, flags,
            bias_addr, ids_ptr, vals_addr, scale_bits,
            xq_addr, xsf_addr, real_rows_addr, wp_desc_addr,
            m_group, m_own, capacity, sf_stride, rank, wp_row_offset,
        ).launch(
            grid=(m_own + Int32(1), 1, 1),
            block=(_THREADS, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        router_in: Int64, latent_in: Int64, uc_local: Int64, peer_ptrs: Int64, flags: Int64,
        bias_addr: Int64, ids_ptr: cute.Pointer, vals_addr: Int64, scale_bits: Int64,
        xq_addr: Int64, xsf_addr: Int64, real_rows_addr: Int64, wp_desc_addr: Int64,
        m_group: Int32, m_own: Int32, capacity: Int32, sf_stride: Int32,
        rank: Int32, wp_row_offset: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        arrivals = _lam.arrivals_addr(flags)
        row_bytes = self.vecs * 16

        if cutlass.const_expr(self.probe_addr != 0):
            if tidx == 0:
                _probe(self.probe_addr, bidx, 0)
        if cutlass.const_expr(self.early_bias):
            # AM05: static bias, safe before the PDL wait (threads >= 224 re-read vector 223)
            b_ti = tidx - (tidx // (NUM_EXPERTS // 4)) * (tidx - (NUM_EXPERTS // 4 - 1))
            bq = _ld_nc_v4_f32(bias_addr + Int64(b_ti * 16))
        if cutlass.const_expr(self.use_pdl):
            _lam.griddepcontrol_wait()
        if cutlass.const_expr(self.probe_addr != 0):
            if tidx == 0:
                _probe(self.probe_addr, bidx, 1)

        if bidx == m_own:
            if tidx == 0:
                cur, _, nbytes, _, _, _, _, _ = _lam.lamport_state(flags)
                arrived = _lam.ld_acquire_u32(arrivals)
                while arrived < m_own:
                    arrived = _lam.ld_acquire_u32(arrivals)
                _lam.st_v4(flags, (cur + 1) % _lam.NUM_BUFFERS, cur, nbytes, Int32(1))
                if cutlass.const_expr(self.split_push):
                    _lam.st_v4(flags + Int64(16), Int32(self.sp_bytes), Int32(0), Int32(0), Int32(0))
                else:
                    _lam.st_v4(flags + Int64(16), m_own * row_bytes, Int32(0), Int32(0), Int32(0))
                _lam.st_u32(arrivals, Int32(0))
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_launch_dependents()
        else:
            local_t = bidx
            storage = utils.SmemAllocator().allocate(self.shared_storage)
            scratch = storage.scratch.data_ptr().toint()
            bias_smem = scratch
            logits_smem = bias_smem + _WIDE_BIAS_WORDS * 4
            cand_all = logits_smem + NUM_EXPERTS * 4
            merge_smem = cand_all + 4 * 68 * _CAND_BYTES
            top_smem = merge_smem + 64 * _CAND_BYTES

            cur, dirty, nbytes, dstages, c0, c1, c2, c3 = _lam.lamport_state(flags)
            if cutlass.const_expr(self.early_bias):
                if tidx < NUM_EXPERTS // 4:
                    _sts_v4_f32(bias_smem + tidx * 16, bq[0], bq[1], bq[2], bq[3])
            else:
                if tidx < NUM_EXPERTS // 4:
                    bv = _ld_nc_v4_f32(bias_addr + Int64(tidx * 16))
                    _sts_v4_f32(bias_smem + tidx * 16, bv[0], bv[1], bv[2], bv[3])

            cute.arch.barrier()
            if tidx == 0:
                _lam.red_release_add(arrivals, Int32(1))

            live_m = m_own
            if real_rows_addr != Int64(0):
                rr = _ld_global_i32(real_rows_addr)
                if rr < live_m:
                    live_m = rr
                if live_m < Int32(0):
                    live_m = Int32(0)

            rcp6 = _rcp_approx_ftz(Float32(6.0))
            ids_t = cute.make_tensor(ids_ptr, cute.make_layout(capacity * TOP_K))
            row_xq = xq_addr + Int64(local_t) * Int64(LATENT_ROWS // 2)
            row_xsf = xsf_addr + Int64(local_t) * Int64(sf_stride)

            if cutlass.const_expr(not self.split_push):
                # Phase 1a+1b: Push all remote router + latent slices before polling (0 deadlock!)
                if cutlass.const_expr(self.p1_reorder):
                    # KJ19b-2: one round of plane loads (router + latent), then the same stores/quant as below.
                    if tidx < 224:
                        q = tidx // 28
                        j = tidx - q * 28
                        src_tok = q * m_own + local_t
                        v0 = j * 2
                        peer_uc = _lam.ld_nc_u64(peer_ptrs + Int64(q) * Int64(8))
                        s, la, lb = self._p1_fetch(router_in, latent_in, src_tok, j, m_group)
                        if q == rank:
                            _sts_v4_b32(logits_smem + (rank * 28 + j) * 16, s[0], s[1], s[2], s[3])
                            if local_t < live_m:
                                blk = rank * 28 + j
                                _nvfp4_quant_regs(
                                    la[0], la[1], la[2], la[3], lb[0], lb[1], lb[2], lb[3],
                                    row_xq + Int64(blk * 8), row_xsf + Int64(blk), rcp6,
                                )
                        else:
                            base_dst = _lam.stage_addr(peer_uc, cur, Int32(0), 1, nbytes) + Int64(local_t) * row_bytes
                            _lam.st_v4(base_dst + Int64(rank * self.own_vecs + j) * 16, s[0], s[1], s[2], s[3])
                            off0 = Int64(rank * self.own_vecs + 28 + v0) * 16
                            _lam.st_v4(base_dst + off0, la[0], la[1], la[2], la[3])
                            _lam.st_v4(base_dst + off0 + Int64(16), lb[0], lb[1], lb[2], lb[3])
                else:
                    if tidx < 224:
                        q = tidx // 28
                        j = tidx - q * 28
                        src_tok = q * m_own + local_t
                        s = self.own_router_vec(router_in, src_tok, j, m_group)
                        if q == rank:
                            _sts_v4_b32(logits_smem + (rank * 28 + j) * 16, s[0], s[1], s[2], s[3])
                        else:
                            peer_uc = _lam.ld_nc_u64(peer_ptrs + Int64(q) * Int64(8))
                            push_off = Int64(local_t) * row_bytes + Int64(rank * self.own_vecs + j) * 16
                            _lam.st_v4(
                                _lam.stage_addr(peer_uc, cur, Int32(0), 1, nbytes) + push_off,
                                s[0], s[1], s[2], s[3],
                            )

                    if tidx < 224:
                        q = tidx // 28
                        b = tidx - q * 28
                        src_tok = q * m_own + local_t
                        v0 = b * 2
                        v1 = v0 + 1
                        la = self.own_latent_vec(latent_in, src_tok, v0, m_group)
                        lb = self.own_latent_vec(latent_in, src_tok, v1, m_group)
                        if q == rank:
                            if local_t < live_m:
                                blk = rank * 28 + b
                                _nvfp4_quant_regs(
                                    la[0], la[1], la[2], la[3], lb[0], lb[1], lb[2], lb[3],
                                    row_xq + Int64(blk * 8), row_xsf + Int64(blk), rcp6,
                                )
                        else:
                            peer_uc = _lam.ld_nc_u64(peer_ptrs + Int64(q) * Int64(8))
                            base_dst = _lam.stage_addr(peer_uc, cur, Int32(0), 1, nbytes) + Int64(local_t) * row_bytes
                            off0 = Int64(rank * self.own_vecs + 28 + v0) * 16
                            _lam.st_v4(base_dst + off0, la[0], la[1], la[2], la[3])
                            _lam.st_v4(base_dst + off0 + Int64(16), lb[0], lb[1], lb[2], lb[3])

            if cutlass.const_expr(self.probe_addr != 0):
                if tidx == 0:
                    _probe(self.probe_addr, bidx, 2)
            if cutlass.const_expr(self.wp_fused and self.wp_hoist):
                # AM04: warp 7 takes no part in phases 1/2a; resolve the WP descriptor chain and stage the
                # slot-map meta in smem for warp 0 (published by the barrier after phase 2a).
                if warp == 7:
                    wsm = top_smem + TOP_K * 8
                    msm = wsm + 32
                    h_smap = _ld_global_i64(wp_desc_addr)
                    h_hist = _ld_global_i64(wp_desc_addr + Int64(8))
                    h_flag = _ld_global_i64(wp_desc_addr + Int64(16))
                    h_ok = Int32(0)
                    if h_flag != Int64(0):
                        if _ld_global_i32(h_flag) != Int32(0):
                            h_row = wp_row_offset + local_t
                            h_bnd = _ld_global_i32(_ld_global_i64(wp_desc_addr + Int64(24)))
                            h_ok = Int32(1)
                            if h_bnd >= Int32(0) and h_row >= h_bnd:
                                h_ok = Int32(0)
                            if h_ok != Int32(0):
                                h_msk = _ld_global_i64(wp_desc_addr + Int64(32))
                                if h_msk != Int64(0):
                                    h_mlen = Int32(_ld_global_i64(wp_desc_addr + Int64(40)))
                                    if h_row >= h_mlen or _ld_global_i8_as_i32(h_msk + Int64(h_row)) == Int32(0):
                                        h_ok = Int32(0)
                    if h_smap != Int64(0):
                        mv = [_ld_nc_v4_f32(h_smap + Int64((i * 32 + lane) * 16)) for i in range(NUM_EXPERTS // 128)]
                        for i in cutlass.range_constexpr(NUM_EXPERTS // 128):
                            _sts_v4_f32(msm + (i * 32 + lane) * 16, mv[i][0], mv[i][1], mv[i][2], mv[i][3])
                    if lane == 0:
                        _sts_b32(wsm, h_ok)
                        _sts_b32(wsm + 4, Int32(h_hist))
                        _sts_b32(wsm + 8, Int32(h_hist >> Int64(32)))
                        _sts_b32(wsm + 12, Int32(h_smap))
                        _sts_b32(wsm + 16, Int32(h_smap >> Int64(32)))
            # Phase 2a ONLY: Poll remote router slices into logits_smem, then IMMEDIATELY barrier!
            local_stage = _lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes) + Int64(local_t) * row_bytes
            sp_stage = _lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes)
            if cutlass.const_expr(self.split_push):
                if tidx < 224:
                    q = tidx // 28
                    j = tidx - q * 28
                    rsrc = sp_stage + Int64((q * self.router_planes * _SP_TOK + local_t) * (self.router_pad * 4) + j * 16)
                    rw0 = [_lam.ld_volatile_v4(rsrc + Int64(z * _SP_TOK * self.router_pad * 4)) for z in range(self.router_planes)]
                    rw = []
                    for z in cutlass.range_constexpr(self.router_planes):
                        w = rw0[z]
                        while _lam.clean4(w[0], w[1], w[2], w[3]) == 0:
                            w = _lam.ld_volatile_v4(rsrc + Int64(z * _SP_TOK * self.router_pad * 4))
                        rw.append(w)
                    acc = [rw[0][0], rw[0][1], rw[0][2], rw[0][3]]
                    for z in cutlass.range_constexpr(1, self.router_planes):
                        acc = [_mhs._add_f32_words(acc[e], rw[z][e]) for e in range(4)]
                    s = [sanitize_f32(acc[e]) for e in range(4)]
                    _sts_v4_b32(logits_smem + (q * 28 + j) * 16, s[0], s[1], s[2], s[3])
            else:
                if tidx < 224:
                    q = tidx // 28
                    j = tidx - q * 28
                    if q != rank:
                        recv_r = Int64(q * self.own_vecs + j) * 16
                        rr_v = _lam.poll_v4(local_stage + recv_r)
                        _sts_v4_b32(logits_smem + (q * 28 + j) * 16, rr_v[0], rr_v[1], rr_v[2], rr_v[3])

            cute.arch.barrier()
            if cutlass.const_expr(self.probe_addr != 0):
                if tidx == 0:
                    _probe(self.probe_addr, bidx, 3)

            # OVERLAPPED SPLIT:
            #   Warps 0..3: 4-warp parallel Top-16 routing (4x faster tanh/scan!)
            #   Warps 4..7: Phase 2b remote latent poll + NVFP4 quant + pad + Phase 4 dirty clear!
            if warp < 4:
                if local_t < live_m:
                    self._warp_top16_7slots(
                        warp, lane, logits_smem, bias_smem,
                        cand_all + warp * 68 * _CAND_BYTES, merge_smem,
                    )
                    if cutlass.const_expr(self.probe_addr != 0):
                        if tidx == 0:
                            _probe(self.probe_addr, bidx, 7)
                    _bar_sync_w03()
                    if cutlass.const_expr(self.probe_addr != 0):
                        if tidx == 0:
                            _probe(self.probe_addr, bidx, 8)
                    if warp == 0:
                        for c0_i in cutlass.range_constexpr(2):
                            c_idx = lane + c0_i * 32
                            key = _lds_b64_or_zero(Int32(1), merge_smem + c_idx * _CAND_BYTES)
                            rk = Int32(0)
                            for o in cutlass.range_constexpr(0, 64, 4):
                                rk = _count_greater4(rk, merge_smem + o * _CAND_BYTES, key)
                            if rk < TOP_K:
                                _sts_b32(top_smem + rk * 8, Int32(65535) - (Int32(key) & Int32(0xFFFF)))
                                _sts_b32(top_smem + rk * 8 + 4, _lds_b32(merge_smem + c_idx * _CAND_BYTES + 8))
                        _syncwarp()
                        if cutlass.const_expr(self.probe_addr != 0):
                            if tidx == 0:
                                _probe(self.probe_addr, bidx, 9)
                        expert = Int32(0)
                        score = Float32(0.0)
                        if lane < TOP_K:
                            expert = _lds_b32(top_smem + lane * 8)
                            score = _lds_f32(top_smem + lane * 8 + 4)
                        total = _warp_sum_f32(score)
                        weight = Float32(0.0)
                        if _unit_scale_fast_path(scale_bits, total) != 0:
                            weight = _div_rn_f32(score, total)
                        else:
                            weight = _renormalize(score, total, scale_bits)
                        weight_bits = _f32_bits(weight)
                        if lane < TOP_K:
                            out = local_t * TOP_K + lane
                            if cutlass.const_expr(self.wp_fused and self.wp_hoist):
                                wsm = top_smem + TOP_K * 8
                                msm = wsm + 32
                                if _lds_i32(wsm) != Int32(0):
                                    win_lg = _lds_i32(logits_smem + expert * 4)
                                    if (win_lg & Int32(0x7FFFFFFF)) != Int32(0):
                                        h_hist = (Int64(_lds_i32(wsm + 8)) << Int64(32)) | (
                                            Int64(_lds_i32(wsm + 4)) & Int64(0xFFFFFFFF)
                                        )
                                        _red_global_add_i32(h_hist + Int64(expert * 4), Int32(1))
                                h_smap = (Int64(_lds_i32(wsm + 16)) << Int64(32)) | (
                                    Int64(_lds_i32(wsm + 12)) & Int64(0xFFFFFFFF)
                                )
                                if h_smap != Int64(0):
                                    meta = _lds_i32(msm + expert * 4)
                                    copies = meta >> Int32(16)
                                    if copies != Int32(0):
                                        start = meta & Int32(0xFFFF)
                                        g_row_u = Uint32(local_t + wp_row_offset)
                                        h_u = (g_row_u * Uint32(0x9E3779B1)) >> Uint32(16)
                                        j_i = Int32(h_u % Uint32(copies))
                                        expert = _ld_global_nc_i32(
                                            h_smap + Int64((NUM_EXPERTS + start + j_i) * 4)
                                        )
                                    else:
                                        expert = meta
                            if cutlass.const_expr(self.wp_fused and not self.wp_hoist):
                                wp_flag_p = _ld_global_i64(wp_desc_addr + Int64(16))
                                if wp_flag_p != Int64(0):
                                    if _ld_global_i32(wp_flag_p) != Int32(0):
                                        g_row = wp_row_offset + local_t
                                        wp_bnd = _ld_global_i32(_ld_global_i64(wp_desc_addr + Int64(24)))
                                        ok = Int32(1)
                                        if wp_bnd >= Int32(0) and g_row >= wp_bnd:
                                            ok = Int32(0)
                                        if ok != Int32(0):
                                            wp_msk = _ld_global_i64(wp_desc_addr + Int64(32))
                                            if wp_msk != Int64(0):
                                                wp_mlen = Int32(_ld_global_i64(wp_desc_addr + Int64(40)))
                                                if g_row >= wp_mlen or _ld_global_i8_as_i32(wp_msk + Int64(g_row)) == Int32(0):
                                                    ok = Int32(0)
                                        if ok != Int32(0):
                                            win_lg = _lds_i32(logits_smem + expert * 4)
                                            if (win_lg & Int32(0x7FFFFFFF)) != Int32(0):
                                                _red_global_add_i32(
                                                    _ld_global_i64(wp_desc_addr + Int64(8)) + Int64(expert * 4),
                                                    Int32(1),
                                                )
                                smap_p = _ld_global_i64(wp_desc_addr)
                                if smap_p != Int64(0):
                                    # Supports both flat slot_map and L6 S=1024 replicated (copies = meta >> 16)!
                                    meta = _ld_global_nc_i32(smap_p + Int64(expert * 4))
                                    copies = meta >> Int32(16)
                                    if copies != Int32(0):
                                        start = meta & Int32(0xFFFF)
                                        g_row_u = Uint32(local_t + wp_row_offset)
                                        h_u = (g_row_u * Uint32(0x9E3779B1)) >> Uint32(16)
                                        j_i = Int32(h_u % Uint32(copies))
                                        expert = _ld_global_nc_i32(
                                            smap_p + Int64((NUM_EXPERTS + start + j_i) * 4)
                                        )
                                    else:
                                        expert = meta
                            ids_t[out] = ids_t.element_type(expert)
                            _st_global_b32(vals_addr + Int64(out * 4), weight_bits)
                else:
                    if warp == 0 and lane < TOP_K:
                        out = local_t * TOP_K + lane
                        ids_t[out] = ids_t.element_type(-1)
                        _st_global_b32(vals_addr + Int64(out * 4), Int32(0))
                if cutlass.const_expr(self.probe_addr != 0):
                    if tidx == 0:
                        _probe(self.probe_addr, bidx, 4)
            else:
                t4 = tidx - Int32(128)
                # Phase 2b: Remote latent poll + NVFP4 quant (224 blocks across 128 threads = 2 passes!)
                for pass_i in cutlass.range_constexpr(2):
                    blk_idx = t4 + Int32(pass_i * 128)
                    if blk_idx < Int32(224):
                        q = blk_idx // Int32(28)
                        b = blk_idx - q * Int32(28)
                        if cutlass.const_expr(self.split_push):
                            lsrc = sp_stage + Int64(self.sp_latent_off) + Int64((q * self.latent_planes * _SP_TOK + local_t) * (self.latent_pad * 4) + b * 64)
                            lw0 = [[_lam.ld_volatile_v4(lsrc + Int64(z * _SP_TOK * self.latent_pad * 4 + 16 * kk)) for kk in range(4)]
                                   for z in range(self.latent_planes)]
                            lw = []
                            for z in cutlass.range_constexpr(self.latent_planes):
                                row = []
                                for kk in cutlass.range_constexpr(4):
                                    w = lw0[z][kk]
                                    while _lam.clean4(w[0], w[1], w[2], w[3]) == 0:
                                        w = _lam.ld_volatile_v4(lsrc + Int64(z * _SP_TOK * self.latent_pad * 4 + 16 * kk))
                                    row.append(w)
                                lw.append(row)
                            outs = []
                            for h in cutlass.range_constexpr(2):
                                a = lw[0][2 * h]
                                bb = lw[0][2 * h + 1]
                                acc8 = [a[0], a[1], a[2], a[3], bb[0], bb[1], bb[2], bb[3]]
                                for z in cutlass.range_constexpr(1, self.latent_planes):
                                    pa = lw[z][2 * h]
                                    pb = lw[z][2 * h + 1]
                                    nxt = [pa[0], pa[1], pa[2], pa[3], pb[0], pb[1], pb[2], pb[3]]
                                    acc8 = [_mhs._add_f32_words(acc8[e], nxt[e]) for e in range(8)]
                                o0 = _mhs._bf16x2_of_f32_words(acc8[0], acc8[1])
                                o1 = _mhs._bf16x2_of_f32_words(acc8[2], acc8[3])
                                o2 = _mhs._bf16x2_of_f32_words(acc8[4], acc8[5])
                                o3 = _mhs._bf16x2_of_f32_words(acc8[6], acc8[7])
                                outs.append([sanitize_f32(o0), sanitize_f32(o1), sanitize_f32(o2), sanitize_f32(o3)])
                            if local_t < live_m:
                                _nvfp4_quant_regs(
                                    outs[0][0], outs[0][1], outs[0][2], outs[0][3], outs[1][0], outs[1][1], outs[1][2], outs[1][3],
                                    row_xq + Int64(blk_idx * 8), row_xsf + Int64(blk_idx), rcp6,
                                )
                        else:
                            if q != rank:
                                recv_l = Int64(q * self.own_vecs + 28 + b * 2) * 16
                                ra = _lam.poll_v4(local_stage + recv_l)
                                rb = _lam.poll_v4(local_stage + recv_l + Int64(16))
                                if local_t < live_m:
                                    _nvfp4_quant_regs(
                                        ra[0], ra[1], ra[2], ra[3], rb[0], rb[1], rb[2], rb[3],
                                        row_xq + Int64(blk_idx * 8), row_xsf + Int64(blk_idx), rcp6,
                                    )
                if bidx == 0:
                    tot_pad = (capacity - m_own) * TOP_K
                    for ps in cutlass.range(t4, tot_pad, Int32(128), unroll=1):
                        slot = m_own * TOP_K + ps
                        ids_t[slot] = ids_t.element_type(-1)
                        _st_global_b32(vals_addr + Int64(slot * 4), Int32(0))
                # Phase 4: Re-arm previous dirty Lamport buffer in parallel with Warps 0..3 routing!
                _lam.clear_dirty_stages(
                    uc_local, dirty, nbytes, dstages, c0, c1, c2, c3,
                    bidx * Int32(128) + t4, m_own * Int32(128),
                )
                if cutlass.const_expr(self.probe_addr != 0):
                    if tidx == 128:
                        _probe(self.probe_addr, bidx, 5)

            cute.arch.barrier()
            if cutlass.const_expr(self.probe_addr != 0):
                if tidx == 0:
                    _probe(self.probe_addr, bidx, 6)
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_launch_dependents()
