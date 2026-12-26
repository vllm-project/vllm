# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-CTA K3.1 AttnRes, residual add, quad RMSNorm and optional mid-M MXFP8.

Install alongside attn_res.py. Each CTA processes one row in two 448-vector
stripes. The two stripes retain separate warp partials to reproduce the
28-part reduction order of AttnResFastKernel(cluster=4, quad=True).

Two-shot requires an ordered LamportWorkspace and the same transport on all
ranks. Set TRTLLM_K31_LAMPORT_COL_TWOSHOT before compiling the push producer
and keep it fixed through graph replay. The column layout uses one shard of
every row on each rank. The row layout uses whole rows, owners first.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cutlass_dsl import dsl_user_op

def get_env_enable_pdl(): return False
from . import lamport_ar as _lam
from .col_mx import _bf16x2_inv_scale, _quant_bf16x8_to_e4m3, _ue8m0_of_amax
from . import attn_res as _ar

HIDDEN_SIZE = 7168
_ROW_BYTES = HIDDEN_SIZE * 2
_THREADS = 448
_WARPS = _THREADS // 32
_PASSES = 2
_PARTS = _WARPS * _PASSES
assert _THREADS * _PASSES * 8 == HIDDEN_SIZE and _THREADS % 32 == 0


@dsl_user_op
def _sts_f32(addr, value, *, loc=None, ip=None):
    _ar._asm_se(
        None,
        [_ar._iv(addr, loc=loc, ip=ip), _ar._fv(value, loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        loc=loc,
        ip=ip,
    )


def _unpack8(words):
    values = []
    for word in words:
        lo, hi = _ar._unpack_bf16x2(word)
        values.extend((lo, hi))
    return values


def _pack8(values):
    return [_ar._pack_bf16x2(values[2 * i], values[2 * i + 1]) for i in range(4)]


def _dot8(x, y):
    total = _ar._zero_f32()
    for e in range(8):
        total = _ar._fma(x[e], y[e], total)
    return total


def _sf_r128c4(row, group):
    """Byte offset in the ``[M/128][K/128][512]`` scale layout of block-scaled GEMMs."""
    r = row & 127
    return ((row >> 7) * (HIDDEN_SIZE // 128) + (group >> 2)) * 512 + (r & 31) * 16 + (r >> 5) * 4 + (group & 3)


@cute.jit
def _store_mx(words, vec: Int32, token: Int32, m: Int32, codes: Int64, scales: Int64, blocks: Int32):
    # Quantize the exact BF16 words sent to output. Each aligned group of
    # four lanes covers one 32-element group, including across stripe 1.
    amax = _ar._mx_absmax_bf16x8(words[0], words[1], words[2], words[3])
    amax = _ar._mx_absmax_bf16x2(amax, _ar._shfl_xor_b32(amax, 1))
    amax = _ar._mx_absmax_bf16x2(amax, _ar._shfl_xor_b32(amax, 2))
    exponent = _ue8m0_of_amax(amax)
    inv = _bf16x2_inv_scale(exponent)
    q0, q1 = _quant_bf16x8_to_e4m3(words[0], words[1], words[2], words[3], inv)
    _ar._stg_v2_if(Int32(1), codes + Int64(token) * HIDDEN_SIZE + Int64(vec) * 8, q0, q1)
    if (vec & 3) == 0:
        g = vec >> 2
        _ar._stg_u8(scales + Int64(_sf_r128c4(token, g)), exponent)
        pad = m + token
        while pad < blocks * 128:
            _ar._stg_u8(scales + Int64(_sf_r128c4(pad, g)), Int32(127))
            pad = pad + m


class AttnRes1CtaKernel:
    """One row per CTA. All input and output rows are contiguous BF16[7168]."""

    def __init__(
        self,
        num_candidates: int,
        *,
        use_pdl: bool = True,
        mailbox: bool = False,
        finish_world: int = 0,
        finish_chunk: int = 8,
        mx_out: bool = False,
        col_twoshot: bool = False,
        fast_pdl: bool = False,
    ):
        if not 2 <= num_candidates <= 9:
            raise ValueError("expected 1..8 saved snapshots")
        if finish_world and (mailbox or finish_world < 2 or finish_chunk < 1):
            raise ValueError("two-shot requires world >= 2, chunk >= 1 and no mailbox")
        if col_twoshot and (not finish_world or HIDDEN_SIZE % (8 * finish_world)):
            raise ValueError("column ownership requires a whole number of 16-byte vectors per rank")
        self.k = num_candidates - 1
        self.use_pdl = bool(use_pdl)
        self.mailbox = bool(mailbox)
        self.finish_world = int(finish_world)
        self.finish_chunk = int(finish_chunk)
        self.col_twoshot = bool(col_twoshot)
        self.fast_pdl = bool(fast_pdl and mailbox and use_pdl)
        self.mx_out = bool(mx_out)
        self.width = 1 << (2 * self.k - 1).bit_length()
        self.shift = 5 - (self.width.bit_length() - 1)
        # Disjoint, 16-byte aligned regions. No reuse races with late warps.
        self.snap_floats = _PARTS * 2 * self.k
        self.stats_floats = self.snap_floats + _PARTS * 4
        self.smem_floats = self.stats_floats + (12 if finish_world else 0)

    @cute.jit
    def __call__(
        self,
        layer_addr: Int64,
        add_addr: Int64,
        flags_addr: Int64,
        block_addr: Int64,
        res_addr: Int64,
        rms_addr: Int64,
        out_w_addr: Int64,
        out_addr: Int64,
        upd_addr: Int64,
        lam_mc: Int64,
        lam_rank: Int32,
        m: Int32,
        eps: Float32,
        out_eps: Float32,
        mx_q_addr: Int64,
        mx_s_addr: Int64,
        mx_sf_blocks: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            red: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.smem_floats], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            layer_addr, add_addr, flags_addr, block_addr, res_addr, rms_addr, out_w_addr,
            out_addr, upd_addr, lam_mc, lam_rank, m, eps, out_eps,
            mx_q_addr, mx_s_addr, mx_sf_blocks,
        ).launch(
            grid=(m, 1, 1),
            block=(_THREADS, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _start_twoshot(
        self, flags: Int64, meta: Int32, tidx: Int32, m: Int32, rank: Int32,
    ):
        # Only the leader reads global state. Take the ticket AFTER capturing
        # all eight words. The last ticket can then rotate at its epilogue,
        # even if an older CTA is still working from its private copy.
        if tidx == 0:
            cur, dirty, nbytes, stages, c0, c1, c2, c3 = _lam.lamport_state(flags)
            ticket = _lam.atom_add_acq_rel_u32(_lam.arrivals_addr(flags), Int32(1))
            _ar._sts_v4_b32(meta, cur, dirty, nbytes, stages)
            _ar._sts_v4_b32(meta + 16, c0, c1, c2, c3)
            _ar._sts_v4_b32(meta + 32, ticket, Int32(0), Int32(0), Int32(0))
        cute.arch.barrier()
        cur, dirty, nbytes, stages = _ar._lds_v4_b32(meta)
        c0, c1, c2, c3 = _ar._lds_v4_b32(meta + 16)
        ticket = _ar._lds_v4_b32(meta + 32)[0]
        # Tickets impose the same increasing row order on resident CTAs at
        # every rank, even when M exceeds the number of available SMs.
        token = ticket
        if cutlass.const_expr(not self.col_twoshot):
            token = _lam.two_shot_token(ticket, m, rank, self.finish_world)
        return token, ticket, cur, dirty, nbytes, stages, c0, c1, c2, c3

    @cute.jit
    def _publish_shard(
        self, uc: Int64, mc: Int64, cur: Int32, nbytes: Int32, row: Int64, rank: Int32, tidx: Int32,
    ):
        # Invert owner = elem // shard. Local vector j belongs at
        # elem = rank * shard + 8*j. Sender slots are only shard_bytes apart.
        # Do this BEFORE polling either stripe, including for owners 4..7.
        shard_bytes = _ROW_BYTES // self.finish_world
        if tidx < shard_bytes // 16:
            local = Int64(tidx) * 16
            scatter = _lam.stage_addr(uc, cur, Int32(0), 2, nbytes)
            acc = _lam.poll_reduce_v4(
                scatter + row + local, shard_bytes, self.finish_world, self.finish_chunk
            )
            words = [
                _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[2 * i], acc[2 * i + 1]))
                for i in range(4)
            ]
            bcast = _lam.stage_addr(mc, cur, Int32(1), 2, nbytes)
            _lam.multimem_st_v4(bcast + row + Int64(rank) * shard_bytes + local, *words)

    @cute.jit
    def _snapshot_softmax(self, smem: Int32, lane: Int32, eps: Float32):
        # One lane per candidate. Load two successive (sq, dot) pairs
        # together, adding in the reference order 0, 1, ..., 27.
        logit = _ar._neg_flt_max()
        if lane < self.k:
            sq = _ar._zero_f32()
            dot = _ar._zero_f32()
            for j in cutlass.range_constexpr(_PARTS // 2):
                s0, d0, s1, d1 = _ar._lds_v4_f32(smem + (j * self.k + lane) * 16)
                sq = _ar._add(_ar._add(sq, s0), s1)
                dot = _ar._add(_ar._add(dot, d0), d1)
            logit = _ar._mul_ftz(dot, _ar._rsigma(sq, eps))
        snap_max = _ar._warp_max(logit)
        weight = _ar._zero_f32()
        if lane < self.k:
            weight = _ar._ex2_scaled(_ar._add(logit, -snap_max))
        return weight, snap_max, _ar._warp_sum(weight)

    @cute.jit
    def _quad_scales(
        self, quad: Int32, lane: Int32, snap_max: Float32, snap_sum: Float32,
        eps: Float32, out_eps: Float32,
    ):
        sq = _ar._zero_f32()
        dot = _ar._zero_f32()
        cross = _ar._zero_f32()
        psq = _ar._zero_f32()
        if lane < _PARTS:
            sq, dot, cross, psq = _ar._lds_v4_f32(quad + lane * 16)
        total = _ar._warp_transpose_sum([sq, dot, cross, psq], lane)
        xx = _ar._shfl_idx(total, 0)
        xq = _ar._shfl_idx(total, 8)
        px = _ar._shfl_idx(total, 16)
        pp = _ar._shfl_idx(total, 24)
        last = _ar._mul_ftz(xq, _ar._rsigma(xx, eps))
        new_max = _ar._max_ftz(snap_max, last)
        a = _ar._ex2_scaled(_ar._add(snap_max, -new_max))
        b = _ar._ex2_scaled(_ar._add(last, -new_max))
        den = _ar._fma(snap_sum, a, b)
        # ||a*P + b*X||^2, with the same FMA nesting as the quad reference.
        aa = _ar._mul_ftz(a, a)
        bb = _ar._mul_ftz(b, b)
        ab2 = _ar._mul_ftz(_ar._mul_ftz(Float32(2.0), a), b)
        ss = _ar._fma(aa, pp, _ar._fma(ab2, px, _ar._mul_ftz(bb, xx)))
        rs = _ar._rsigma_den(ss, out_eps, den)
        return _ar._mul_ftz(a, rs), _ar._mul_ftz(b, rs)

    @cute.kernel
    def kernel(
        self,
        layer_addr: Int64,
        add_addr: Int64,
        flags_addr: Int64,
        block_addr: Int64,
        res_addr: Int64,
        rms_addr: Int64,
        out_w_addr: Int64,
        out_addr: Int64,
        upd_addr: Int64,
        lam_mc: Int64,
        lam_rank: Int32,
        m: Int32,
        eps: Float32,
        out_eps: Float32,
        mx_q_addr: Int64,
        mx_s_addr: Int64,
        mx_sf_blocks: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        smem = storage.red.data_ptr().toint()
        quad = smem + self.snap_floats * 4
        cols = [Int64(p * _THREADS + tidx) * 16 for p in range(_PASSES)]
        q = []
        for p in cutlass.range_constexpr(_PASSES):
            rw = _unpack8(_ar._ldg_v4(res_addr + cols[p], True))
            nw = _unpack8(_ar._ldg_v4(rms_addr + cols[p], True))
            q.append([_ar._mul_ftz(rw[e], nw[e]) for e in range(8)])

        token = bidx
        ticket = Int32(0)
        cur = Int32(0)
        nbytes = Int32(0)
        if cutlass.const_expr(self.finish_world > 0):
            # Early-poll TwoShot Lamport BEFORE griddepcontrol.wait (matching AttnResFastKernel's
            # exact PDL contract: producer triggers only after its own wait, so Lamport state is final
            # and previous dirty buffer readers are done; all global stores below follow griddepcontrol.wait!).
            meta = smem + self.stats_floats * 4
            token, ticket, cur, dirty, nbytes, stages, c0, c1, c2, c3 = self._start_twoshot(
                flags_addr, meta, tidx, m, lam_rank
            )
            if cutlass.const_expr(self.col_twoshot):
                self._publish_shard(
                    add_addr, lam_mc, cur, nbytes, Int64(token) * _ROW_BYTES, lam_rank, tidx
                )
            _lam.clear_dirty_stages(
                add_addr, dirty, nbytes, stages, c0, c1, c2, c3,
                bidx * _THREADS + tidx, m * _THREADS,
            )

        row = Int64(token) * _ROW_BYTES
        plane = Int64(_ROW_BYTES)
        # Keep the packed snapshots for the premix. No second global read.
        snaps = [
            [_ar._ldg_v4(block_addr + plane * n + Int64(token) * flags_addr + cols[p], True) for n in range(self.k)]
            for p in range(_PASSES)
        ]
        for p in cutlass.range_constexpr(_PASSES):
            stats = []
            for n in cutlass.range_constexpr(self.k):
                v = _unpack8(snaps[p][n])
                stats.append(_dot8(v, v))
                stats.append(_dot8(v, q[p]))
            for _ in cutlass.range_constexpr(self.width - 2 * self.k):
                stats.append(_ar._zero_f32())
            partial = _ar._warp_transpose_sum(stats, lane)
            # Layout [part // 2, snapshot, part % 2, sq_or_dot].
            part = p * _WARPS + warp
            stat = lane >> self.shift
            if (lane & ((1 << self.shift) - 1)) == 0:
                if stat < 2 * self.k:
                    pair = (part >> 1) * self.k + (stat >> 1)
                    off = pair * 16 + (part & 1) * 8 + (stat & 1) * 4
                    _sts_f32(smem + off, partial)
        cute.arch.barrier()
        weight, snap_max, snap_sum = self._snapshot_softmax(smem, lane, eps)
        weights = [_ar._shfl_idx(weight, n) for n in range(self.k)]
        premix = []
        premix_sq = []
        for p in cutlass.range_constexpr(_PASSES):
            acc = [_ar._zero_f32() for _ in range(8)]
            for n in cutlass.range_constexpr(self.k):
                v = _unpack8(snaps[p][n])
                for e in cutlass.range_constexpr(8):
                    acc[e] = _ar._fma(weights[n], v[e], acc[e])
            premix.append(acc)
            premix_sq.append(_dot8(acc, acc))

        out_w = [_ar._ldg_v4(out_w_addr + cols[p], True) for p in range(_PASSES)]
        if cutlass.const_expr(self.use_pdl and not self.finish_world and not self.fast_pdl):
            _ar._griddepcontrol_wait()
        prefix = [_ar._ldg_v4(layer_addr + row + cols[p], False) for p in range(_PASSES)]
        updated = []
        for p in cutlass.range_constexpr(_PASSES):
            if cutlass.const_expr(self.mailbox):
                words = _ar._poll_mailbox_v4(Int32(1), add_addr + row + cols[p])
            elif cutlass.const_expr(self.col_twoshot):
                # The full broadcast row includes our own multicast shard.
                src = _lam.stage_addr(add_addr, cur, Int32(1), 2, nbytes)
                words = _lam.poll_v4(src + row + cols[p])
            elif cutlass.const_expr(self.finish_world > 0):
                words = _lam.finish_two_shot_v4(
                    add_addr, lam_mc, cur, nbytes, token, Int32(p * _THREADS + tidx) * 16,
                    lam_rank, Int32(1), self.finish_world, self.finish_chunk, HIDDEN_SIZE,
                )
            else:
                words = _ar._ldg_v4(add_addr + row + cols[p], False)
            pre = _unpack8(prefix[p])
            add = _unpack8(words)
            x = [_ar._round_bf16(_ar._add(pre[e], add[e])) for e in range(8)]
            updated.append(x)
            if cutlass.const_expr(self.mailbox):
                _lam.st_v4(upd_addr + row + cols[p], *_pack8(x))
                if cutlass.const_expr(not self.fast_pdl):
                    _ar._rearm_mailbox_v4(Int32(1), add_addr + row + cols[p])
            elif cutlass.const_expr(not self.finish_world):
                _lam.st_v4(upd_addr + row + cols[p], *_pack8(x))

            stat4 = [_dot8(x, x), _dot8(x, q[p]), _dot8(premix[p], x), premix_sq[p]]
            partial4 = _ar._warp_transpose_sum(stat4, lane)
            # One writer per statistic. No shuffle is inside a divergent branch.
            if (lane & 7) == 0:
                _sts_f32(quad + (p * _WARPS + warp) * 16 + (lane >> 3) * 4, partial4)

        # The only post-poll reduction barrier. No mixed-row RMS exchange.
        cute.arch.barrier()
        ca, cp = self._quad_scales(quad, lane, snap_max, snap_sum, eps, out_eps)
        if cutlass.const_expr(self.finish_world > 0 and self.use_pdl):
            # Wait for producer grid strictly BEFORE global stores (matching AttnResFastKernel L2458!)
            _ar._griddepcontrol_wait()
        for p in cutlass.range_constexpr(_PASSES):
            if cutlass.const_expr(self.finish_world > 0):
                _lam.st_v4(upd_addr + row + cols[p], *_pack8(updated[p]))
            wo = _unpack8(out_w[p])
            y = []
            for e in cutlass.range_constexpr(8):
                norm = _ar._fma(cp, updated[p][e], _ar._mul_ftz(ca, premix[p][e]))
                y.append(_ar._mul_ftz(norm, wo[e]))
            ow = _pack8(y)
            _lam.st_v4(out_addr + row + cols[p], *ow)
            if cutlass.const_expr(self.mx_out):
                _store_mx(ow, p * _THREADS + tidx, token, m, mx_q_addr, mx_s_addr, mx_sf_blocks)

        if cutlass.const_expr(self.fast_pdl):
            cute.arch.barrier()
            _ar._griddepcontrol_launch_dependents()
            _ar._griddepcontrol_wait()
            for p in cutlass.range_constexpr(_PASSES):
                _ar._rearm_mailbox_v4(Int32(1), add_addr + row + cols[p])

        if cutlass.const_expr(self.finish_world > 0):
            if tidx == 0:
                _lam.arrive_rotate(
                    flags_addr, ticket, m, cur, nbytes, m, self.finish_world, HIDDEN_SIZE, False, 0
                )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.barrier()
            _ar._griddepcontrol_launch_dependents()


@functools.cache
def _compiled_1cta(
    num_candidates: int,
    use_pdl: bool,
    mailbox: bool,
    finish_world: int,
    finish_chunk: int,
    mx_out: bool,
    device_idx: int,
    col_twoshot: bool = False,
    fast_pdl: bool = False,
):
    kernel = AttnRes1CtaKernel(
        num_candidates,
        use_pdl=use_pdl,
        mailbox=mailbox,
        finish_world=finish_world,
        finish_chunk=finish_chunk,
        mx_out=mx_out,
        col_twoshot=col_twoshot,
        fast_pdl=fast_pdl,
    )
    addr = Int64(1 << 20)
    with torch.accelerator.device_index(device_idx):
        return cute.compile(
            kernel,
            addr, addr, addr, addr, addr, addr, addr, addr, addr, addr,
            Int32(0), Int32(128), Float32(1e-6), Float32(1e-6),
            addr, addr, Int32(1), cuda.CUstream(0),
            # Four warp schedulers, up to four warps per scheduler at 448
            # threads. Keep even the N=9 specialization within one SM.
            options="--ptxas-options '--maxrregcount=128 --override-directive-values'",
        )


def _run(
    prefix, block, res_weight, rms_weight, out_weight, rms_eps, out_eps,
    mx_out, use_pdl, *, mailbox=None, ws=None, finish_chunk=8, col_twoshot=False,
):
    m = int(prefix.shape[0])
    if m < 1 or prefix.shape[-1] != HIDDEN_SIZE:
        raise ValueError("expected a nonempty [M, 7168] prefix")
    if mx_out is not None and mx_out[2] * 128 < m:
        raise ValueError("mx_out needs at least ceil(M / 128) scale blocks")
    pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
    world = 0 if ws is None else ws.world
    fn = _compiled_1cta(
        int(block.shape[0]) + 1, pdl, mailbox is not None, world, finish_chunk,
        mx_out is not None, prefix.device.index, col_twoshot,
    )
    output = torch.empty_like(prefix)
    updated = torch.empty_like(prefix)
    fn(
        Int64(prefix.data_ptr()),
        Int64(mailbox.data_ptr() if ws is None else ws.uc_local),
        Int64(block.stride(1) * block.element_size() if ws is None else ws.flags.data_ptr()),
        Int64(block.data_ptr()),
        Int64(res_weight.data_ptr()),
        Int64(rms_weight.data_ptr()),
        Int64(out_weight.data_ptr()),
        Int64(output.data_ptr()),
        Int64(updated.data_ptr()),
        Int64(0 if ws is None else ws.mc_base),
        Int32(0 if ws is None else ws.rank),
        Int32(m),
        Float32(rms_eps),
        Float32(out_eps),
        Int64(mx_out[0].data_ptr() if mx_out is not None else 0),
        Int64(mx_out[1].data_ptr() if mx_out is not None else 0),
        Int32(mx_out[2] if mx_out is not None else 0),
        cuda.CUstream(torch.cuda.current_stream(prefix.device).cuda_stream),
    )
    return updated, output


def run_attn_res_1cta_mailbox(
    prefix: torch.Tensor,
    mailbox: torch.Tensor,
    block: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    out_weight: torch.Tensor,
    rms_eps: float,
    out_eps: float,
    *,
    mx_out: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    use_pdl: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Consume and re-arm the first M mailbox rows, returning (updated, output)."""
    return _run(
        prefix, block, res_weight, rms_weight, out_weight, rms_eps, out_eps,
        mx_out, use_pdl, mailbox=mailbox,
    )


def run_attn_res_1cta_lamport_twoshot(
    prefix: torch.Tensor,
    ws: "_lam.LamportWorkspace",
    block: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    out_weight: torch.Tensor,
    rms_eps: float,
    out_eps: float,
    *,
    finish_chunk: int = 8,
    mx_out: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    use_pdl: bool | None = None,
    col_twoshot: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finish a pushed two-shot call, rotate its workspace and return (updated, output).

    Set col_twoshot=True for a producer compiled with TRTLLM_K31_LAMPORT_COL_TWOSHOT=1.
    Both transports support mx_out=(codes, scales, sf_blocks).
    """
    if ws.world < 2 or not 0 <= ws.rank < ws.world:
        raise ValueError("invalid Lamport world or rank")
    # push_slot and arrive_rotate both specialize on this environment setting.
    # Check on cache hits too. Changing it under a compiled producer is unsafe.
    if bool(col_twoshot) != _lam.lamport_col_twoshot_enabled(ws.world, HIDDEN_SIZE):
        raise ValueError(
            "col_twoshot must match TRTLLM_K31_LAMPORT_COL_TWOSHOT on all ranks "
            "and the push producer must have been compiled with the same layout"
        )
    m = int(prefix.shape[0])
    need = 2 * m * _ROW_BYTES if col_twoshot else _lam.required_bytes(m, HIDDEN_SIZE, ws.world, False)
    if need > ws.bytes_per_buffer:
        raise ValueError(f"Lamport buffer needs {need} bytes, got {ws.bytes_per_buffer}")
    return _run(
        prefix, block, res_weight, rms_weight, out_weight, rms_eps, out_eps,
        mx_out, use_pdl, ws=ws, finish_chunk=finish_chunk, col_twoshot=bool(col_twoshot),
    )
