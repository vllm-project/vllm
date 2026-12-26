# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``TLLM_K31_T3B_TAIL_FUSE=1`` (default off): Zero-Copy EP64 Helix-Nest MoE Tail.

Design:
  - 5-Warp Parallel Batched-Issue Lamport Polling (Warps 3..7 = 160 threads/CTA = 17,920 threads
    across 112 CTAs, 2,240 threads per (n_idx, split_rank) group):
      * B=64 (3,584 vecs/group): <= 2 vecs/thread, ALL issued in parallel (MLP=2, 1 latency round!)
      * B=128 (7,168 vecs/group): <= 4 vecs/thread, ALL issued in parallel (MLP=4, 1 latency round!)
      * Exact divisibility: 2,240 = 10 * 224 (sk2) = 20 * 112 (sk4) -> zero loop division!
      * Dead before epilog_warp starts -> 0 extra register pressure in Warps 4..7!
  - Also exports lightweight diagnostic kernels ``LatentPollOnlyKernel`` (128 CTAs, zero y_owner/
    multimem push/y_grp copy) and ``LatentPollCopyKernel`` (128 CTAs, zero y_owner/multimem push)
    plus ``T3BAsymSplitKGemmKernel`` (asymmetric a_stages=7, b_stages=5, compact 16 KB ao_rd on
    regular y_grp_buf) for timing breakdowns.
"""

from __future__ import annotations

import dataclasses
import functools
import os
from vllm.k31_genphase import _environment
from typing import Optional

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from vllm.k31_genphase import lamport_ar as _lam
from vllm.k31_genphase import (
    moe_tail_splitk_multicast_gemm as _up_sk,
)
from vllm.k31_genphase.moe_tail_primitives import (
    stmc_bf16x8,
)
from vllm.k31_genphase.cutedsl_megamoe.helpers import topk_reduce as _tr_mod
from vllm.k31_genphase.cutedsl_megamoe.quant_def import CombineFormat

_LATENT_DIM = 3584
_HIDDEN_DIM = 7168
_SHARD_DIM_TP8 = 896
_MAX_M_GROUP = 384
_MAX_GROUPS = 16
_CTA_K = _up_sk._CTA_K  # 128
_SMEM_CAPACITY_BYTES = _up_sk._SMEM_CAPACITY_BYTES  # 232448 B
_EVICT_FIRST = _up_sk._EVICT_FIRST
_EPILOG_BARRIER_ID = _up_sk._EPILOG_BARRIER_ID  # 1
_POLL_BARRIER_ID = 2
_LAT_VECS_PER_ROW = _LATENT_DIM // 8  # 448

_ENV_T3B_TAIL_FUSE = "TLLM_K31_T3B_TAIL_FUSE"


def t3b_tail_fuse_enabled() -> bool:
    return _environment.get(_ENV_T3B_TAIL_FUSE, "0").strip().lower() in ("1", "true", "yes", "on")


@dsl_user_op
def _fence_proxy_async_global(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async.global;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_s32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_s32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_bf16x8(address: Int64, packed, *, loc=None, ip=None) -> None:
    words = [packed[i].ir_value(loc=loc, ip=ip) for i in range(4)]
    llvm.inline_asm(
        None,
        [address.ir_value(loc=loc, ip=ip), *words],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# Kernel 1: T3BTopkReduceDirectMcast
# ---------------------------------------------------------------------------


class T3BTopkReduceDirectMcast(_tr_mod.TopkReduce):
    """TopkReduce._reduce_bf16_ll fused with direct register-to-MNNVL-multicast latent push."""

    def __init__(
        self,
        hidden: int = _LATENT_DIM,
        num_topk: int = 16,
        *,
        num_experts: int = 896,
        rms_cluster: int = 2,
        outlive_producer: bool = False,
        early_pdl: bool = True,
        use_multicast_push: bool = True,
        l6_fast: bool = True,
    ) -> None:
        super().__init__(
            hidden,
            num_topk,
            CombineFormat(act_dtype=cutlass.BFloat16, scale_dtype=None, scale_block=None),
            ll_encoded=True,
            num_experts=num_experts,
            shared_term=False,
            outlive_producer=outlive_producer,
            rms_norm=True,
            rms_cluster=rms_cluster,
        )
        self.early_pdl = bool(early_pdl)
        self.use_multicast_push = bool(use_multicast_push)
        self.l6_fast = bool(l6_fast)
        if self.l6_fast:
            self.ll_slot_batch = self.num_topk

    @cute.jit
    def launch_direct(
        self,
        combine_quant: cute.Tensor,
        topk_score: Optional[cute.Tensor],
        topk_indices: cute.Tensor,
        rms_weight: cute.Tensor,
        rms_eps: Float32,
        lat_mc_cur: Int64,
        m_own: Int32,
        tp_rank: Int32,
        stream: _cuda.CUstream,
    ):
        rms_weight = cute.make_tensor(rms_weight.iterator, cute.make_layout((self.hidden,), stride=(1,)))
        combine_quant = cute.make_tensor(
            combine_quant.iterator,
            cute.make_layout((m_own, self.num_topk, self.hidden), stride=combine_quant.stride),
        )
        if cutlass.const_expr(topk_score is not None):
            topk_score = cute.make_tensor(
                topk_score.iterator,
                cute.make_layout((m_own, self.num_topk), stride=topk_score.stride),
            )
        grid = [m_own * Int32(self.rms_cluster), 1, 1]
        block = [self.cta_threads, 1, 1]
        self._reduce_bf16_ll_direct(
            combine_quant,
            topk_score,
            topk_indices,
            rms_weight,
            rms_eps,
            lat_mc_cur,
            m_own,
            tp_rank,
        ).launch(
            grid=grid,
            block=block,
            stream=stream,
            use_pdl=True,
            **({"cluster": [self.rms_cluster, 1, 1]} if self.rms_cluster > 1 else {}),
        )

    @cute.kernel
    def _reduce_bf16_ll_direct(
        self,
        combine_output: cute.Tensor,
        topk_score: Optional[cute.Tensor],
        topk_indices: cute.Tensor,
        rms_weight: cute.Tensor,
        rms_eps: Float32,
        lat_mc_cur: Int64,
        m_own: Int32,
        tp_rank: Int32,
    ):
        hidden_per_thread = self.hidden_per_thread
        hidden_tiles = self.hidden_tiles
        num_topk: cutlass.Constexpr[int] = self.num_topk
        prefetch = self.prefetch

        warp_sums = self._rms_warp_sums()
        if cutlass.const_expr(self.early_pdl):
            if (cute.arch.block_idx()[0] == cute.arch.grid_dim()[0] - Int32(1)) & (
                cute.arch.thread_idx()[0] == Int32(0)
            ):
                _lam.griddepcontrol_launch_dependents()

        token_idx, hidden_tile_idx = self._rms_worker()
        in_range = hidden_tile_idx < Int32(hidden_tiles)

        score_dtype = topk_score.dtype if cutlass.const_expr(topk_score is not None) else cutlass.Float32
        score_reg = cute.make_rmem_tensor((num_topk,), score_dtype)

        if in_range:
            terms = cute.zipped_divide(
                combine_output[token_idx, None, None], (num_topk, hidden_per_thread)
            )[(None, None), (0, hidden_tile_idx)]

            if cutlass.const_expr(topk_score is not None):
                if cutlass.const_expr(prefetch):
                    cute.autovec_copy(topk_score[token_idx, None], score_reg)
            else:
                for k in cutlass.range_constexpr(num_topk):
                    score_reg[k] = score_dtype(1)

            batch: cutlass.Constexpr[int] = self.ll_slot_batch
            acc = cute.make_rmem_tensor((hidden_per_thread,), cutlass.Float32)
            early_weights = None
            if cutlass.const_expr(self.l6_fast):
                weights = cute.zipped_divide(rms_weight, (hidden_per_thread,))[(None,), (hidden_tile_idx,)]
                early_weights = cute.make_rmem_tensor((hidden_per_thread,), rms_weight.element_type)
                cute.autovec_copy(weights, early_weights)

            valid_slots = Int32(0)
            for b in cutlass.range_constexpr(0, num_topk, batch):
                nb: cutlass.Constexpr[int] = min(batch, num_topk - b)
                words = cute.make_rmem_tensor((nb * 2,), Int64)
                for j in cutlass.range_constexpr(nb):
                    low, high = _tr_mod.ld_relaxed_sys_v2_b64(terms[b + j, None].iterator.toint())
                    words[2 * j] = low
                    words[2 * j + 1] = high
                if cutlass.const_expr(b == 0):
                    if cutlass.const_expr(hidden_tiles % 32 == 0):
                        lane_idx = cute.arch.lane_idx()
                        lane_valid = cutlass.Boolean(False)
                        if lane_idx < Int32(num_topk):
                            index = topk_indices[token_idx, lane_idx]
                            if cutlass.const_expr(topk_indices.element_type is cutlass.Int32):
                                lane_valid = cutlass.Uint32(index) < cutlass.Uint32(self.num_experts)
                            else:
                                lane_valid = cutlass.Uint64(index) < cutlass.Uint64(self.num_experts)
                        valid_slots = Int32(cute.arch.vote_ballot_sync(lane_valid))
                    else:
                        valid_slots = Int32(0)
                        for k in cutlass.range_constexpr(num_topk):
                            index = topk_indices[token_idx, Int32(k)]
                            if cutlass.const_expr(topk_indices.element_type is cutlass.Int32):
                                slot_valid = cutlass.Uint32(index) < cutlass.Uint32(self.num_experts)
                            else:
                                slot_valid = cutlass.Uint64(index) < cutlass.Uint64(self.num_experts)
                            if slot_valid:
                                valid_slots = valid_slots | Int32(1 << k)
                if cutlass.const_expr(self.l6_fast):
                    if valid_slots != Int32(0xFFFF):
                        for j in cutlass.range_constexpr(nb):
                            if (valid_slots >> Int32(b + j)) & Int32(1) == Int32(0):
                                words[2 * j] = Int64(-1)
                                words[2 * j + 1] = Int64(-1)
                    stale = Int64(_tr_mod._any_empty_half(words, nb * 4))
                else:
                    for j in cutlass.range_constexpr(nb):
                        if (valid_slots >> Int32(b + j)) & Int32(1) == Int32(0):
                            words[2 * j] = Int64(-1)
                            words[2 * j + 1] = Int64(-1)
                    stale = Int64(0)
                    for j in cutlass.range_constexpr(nb):
                        stale = (
                            stale
                            | _tr_mod._zero_half_mask(words[2 * j])
                            | _tr_mod._zero_half_mask(words[2 * j + 1])
                        )
                while stale != Int64(0):
                    _tr_mod.nanosleep(128)
                    for j in cutlass.range_constexpr(nb):
                        if (
                            _tr_mod._zero_half_mask(words[2 * j])
                            | _tr_mod._zero_half_mask(words[2 * j + 1])
                        ) != Int64(0):
                            low, high = _tr_mod.ld_relaxed_sys_v2_b64(terms[b + j, None].iterator.toint())
                            words[2 * j] = low
                            words[2 * j + 1] = high
                    if cutlass.const_expr(self.l6_fast):
                        stale = Int64(_tr_mod._any_empty_half(words, nb * 4))
                    else:
                        stale = Int64(0)
                        for j in cutlass.range_constexpr(nb):
                            stale = (
                                stale
                                | _tr_mod._zero_half_mask(words[2 * j])
                                | _tr_mod._zero_half_mask(words[2 * j + 1])
                            )
                if cutlass.const_expr(self.l6_fast):
                    if valid_slots == Int32(0xFFFF):
                        for k in cutlass.range_constexpr(num_topk):
                            _tr_mod.st_zero_v4_cs(terms[k, None].iterator.toint())
                    else:
                        for k in cutlass.range_constexpr(num_topk):
                            if (valid_slots >> Int32(k)) & Int32(1) != Int32(0):
                                _tr_mod.st_zero_v4_cs(terms[k, None].iterator.toint())
                for i in cutlass.range_constexpr(nb * 2):
                    words[i] = words[i] ^ Int64(-1)
                values = cute.recast_tensor(words, cutlass.BFloat16)
                if cutlass.const_expr(topk_score is None):
                    packed = cute.recast_tensor(words, Int32)
                    for j in cutlass.range_constexpr(nb):
                        if cutlass.const_expr(b + j == 0):
                            for i in cutlass.range_constexpr(hidden_per_thread):
                                acc[i] = Float32(0.0)
                        _tr_mod.add_bf16_words_into_f32_ptx(
                            packed, j * (hidden_per_thread // 2), acc, hidden_per_thread
                        )
                else:
                    for j in cutlass.range_constexpr(nb):
                        k = b + j
                        if cutlass.const_expr(not prefetch):
                            score_reg[k] = topk_score[token_idx, Int32(k)]
                        score_pair = (Float32(score_reg[k]), Float32(score_reg[k]))
                        for i in cutlass.range_constexpr(0, hidden_per_thread, 2):
                            value_pair = (
                                Float32(values[j * hidden_per_thread + i]),
                                Float32(values[j * hidden_per_thread + i + 1]),
                            )
                            if cutlass.const_expr(k != 0):
                                acc[i], acc[i + 1] = cute.arch.fma_packed_f32x2(
                                    value_pair, score_pair, (acc[i], acc[i + 1])
                                )
                            else:
                                acc[i], acc[i + 1] = cute.arch.fma_packed_f32x2(
                                    value_pair, score_pair, (Float32(0.0), Float32(0.0))
                                )

            if cutlass.const_expr(not self.l6_fast):
                for k in cutlass.range_constexpr(num_topk):
                    if (valid_slots >> Int32(k)) & Int32(1) != Int32(0):
                        _tr_mod.st_zero_v4_cs(terms[k, None].iterator.toint())

            self._apply_rms_norm(acc, rms_weight, rms_eps, hidden_tile_idx, warp_sums, early_weights)

            w0 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[0], acc[1]))
            w1 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[2], acc[3]))
            w2 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[4], acc[5]))
            w3 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[6], acc[7]))
            dst_addr = (
                lat_mc_cur
                + (
                    Int64(tp_rank * m_own + token_idx) * Int64(self.hidden)
                    + Int64(hidden_tile_idx) * Int64(8)
                )
                * Int64(2)
            )
            if cutlass.const_expr(self.use_multicast_push):
                _lam.multimem_st_v4(dst_addr, w0, w1, w2, w3)
            else:
                _lam.st_v4(dst_addr, w0, w1, w2, w3)
        else:
            self._rms_reduce_total(Float32(0.0), warp_sums)

        if cutlass.const_expr(self.outlive_producer):
            if (cute.arch.block_idx()[0] == cute.arch.grid_dim()[0] - Int32(1)) & (
                cute.arch.thread_idx()[0] == Int32(0)
            ):
                cute.arch.griddepcontrol_wait()


# ---------------------------------------------------------------------------
# Diagnostic Helper Kernel: LatentPollOnly / LatentPollCopy (zero y_owner read/push!)
# ---------------------------------------------------------------------------


class LatentPollDrainKernel:
    """128-CTA high-MLP Lamport drain after ``T3BTopkReduceDirectMcast`` (zero y_owner read/push!).

    - ``copy_to_y_grp=False``: polls ``lat_uc_cur`` (0 copy!) + clears ``lat_uc_dirty`` -> UpProj TMA
      reads ``lat_uc_cur`` directly (isolates TMA-on-McastGPUBuffer speed!).
    - ``copy_to_y_grp=True``: polls ``lat_uc_cur`` + copies to ``y_grp`` + clears ``lat_uc_dirty`` ->
      UpProj TMA reads local HBM ``y_grp`` (isolates DirectMcast push speed vs LatentMcastAG push!).
    """

    def __init__(self, copy_to_y_grp: bool = False, early_pdl: bool = True, ctas: int = 128):
        self.copy_to_y_grp = bool(copy_to_y_grp)
        self.early_pdl = bool(early_pdl)
        self.ctas = int(ctas)

    @cute.jit
    def __call__(
        self,
        lat_uc_cur: Int64,
        lat_uc_dirty: Int64,
        y_grp_addr: Int64,
        lat_slot_m_addr: Int64,
        m_group: Int32,
        bi: Int32,
        dirty: Int32,
        stream: _cuda.CUstream,
    ):
        self.kernel(
            lat_uc_cur, lat_uc_dirty, y_grp_addr, lat_slot_m_addr, m_group, bi, dirty
        ).launch(grid=(self.ctas, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        lat_uc_cur: Int64,
        lat_uc_dirty: Int64,
        y_grp_addr: Int64,
        lat_slot_m_addr: Int64,
        m_group: Int32,
        bi: Int32,
        dirty: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        # No griddepcontrol_wait needed: self-validating Lamport poll overlaps T3BTopkReduceDirectMcast!
        if cutlass.const_expr(self.early_pdl):
            _lam.griddepcontrol_launch_dependents()
        gtid = bid * Int32(256) + tid
        nthr = Int32(self.ctas * 256)

        grp_vecs = m_group * Int32(_LAT_VECS_PER_ROW)
        for v in cutlass.range(gtid, grp_vecs, nthr, unroll=1):
            off = Int64(v) * Int64(16)
            r = _lam.poll_v4(lat_uc_cur + off)
            if cutlass.const_expr(self.copy_to_y_grp):
                _lam.st_v4(y_grp_addr + off, r[0], r[1], r[2], r[3])

        clear_m = _ld_global_s32(lat_slot_m_addr + Int64(dirty) * Int64(4))
        if clear_m > Int32(_MAX_M_GROUP):
            clear_m = Int32(_MAX_M_GROUP)
        if clear_m < Int32(0):
            clear_m = Int32(0)
        clear_vecs = clear_m * Int32(_LAT_VECS_PER_ROW)
        for v in cutlass.range(gtid, clear_vecs, nthr, unroll=1):
            _lam.st_sentinel_v4(lat_uc_dirty + Int64(v) * Int64(16))

        if gtid == Int32(0):
            _st_global_s32(lat_slot_m_addr + Int64(bi) * Int64(4), m_group)


@functools.cache
def compile_latent_poll_drain(copy_to_y_grp: bool, early_pdl: bool, device_idx: int):
    k = LatentPollDrainKernel(copy_to_y_grp=copy_to_y_grp, early_pdl=early_pdl)
    a = Int64(1 << 20)
    with torch.accelerator.device_index(device_idx):
        return cute.compile(k, a, a, a, a, Int32(128), Int32(0), Int32(2), _cuda.CUstream(0))


# ---------------------------------------------------------------------------
# T3B v4: LatentPollFastKernel (Zero-Clear, Co-Resident 40-CTA / 128-CTA)
#         + T3BShadowCleanSplitKGemm (Stock Single-Barrier + Idle Warp-3 Clear!)
# ---------------------------------------------------------------------------


class LatentPollFastKernel:
    """Minimal-latency Lamport drain after ``T3BTopkReduceDirectMcast``: ZERO dirty-clearing!

    - ``ctas=40`` (40 + 112 = 152 SMs on GB300 -> 100% co-resident with SplitK UpProj!).
    - Moves ``lat_uc_dirty`` sentinel re-arming completely off the critical path into
      ``T3BShadowCleanSplitKGemm``'s idle Warp 3 so ``griddepcontrol_wait`` in SplitK Warp 1
      releases the microsecond ``lat_uc_cur`` lands from NVSwitch!
    """

    def __init__(self, copy_to_y_grp: bool = False, early_pdl: bool = True, ctas: int = 40):
        self.copy_to_y_grp = bool(copy_to_y_grp)
        self.early_pdl = bool(early_pdl)
        self.ctas = int(ctas)

    @cute.jit
    def __call__(
        self,
        lat_uc_cur: Int64,
        y_grp_addr: Int64,
        m_group: Int32,
        stream: _cuda.CUstream,
    ):
        self.kernel(lat_uc_cur, y_grp_addr, m_group).launch(
            grid=(self.ctas, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        lat_uc_cur: Int64,
        y_grp_addr: Int64,
        m_group: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.early_pdl):
            _lam.griddepcontrol_launch_dependents()
        gtid = bid * Int32(256) + tid
        nthr = Int32(self.ctas * 256)
        grp_vecs = m_group * Int32(_LAT_VECS_PER_ROW)
        for v in cutlass.range(gtid, grp_vecs, nthr, unroll=1):
            off = Int64(v) * Int64(16)
            r = _lam.poll_v4(lat_uc_cur + off)
            if cutlass.const_expr(self.copy_to_y_grp):
                _lam.st_v4(y_grp_addr + off, r[0], r[1], r[2], r[3])


@functools.cache
def compile_latent_poll_fast(copy_to_y_grp: bool, early_pdl: bool, ctas: int, device_idx: int):
    k = LatentPollFastKernel(copy_to_y_grp=copy_to_y_grp, early_pdl=early_pdl, ctas=ctas)
    a = Int64(1 << 20)
    with torch.accelerator.device_index(device_idx):
        return cute.compile(k, a, a, Int32(128), _cuda.CUstream(0))


class T3BShadowCleanSplitKGemm(_up_sk.SplitKDenseGemmKernel):
    """Exact stock single-mbarrier ``SplitKDenseGemmKernel`` + shadow ``lat_uc_dirty`` clear in idle Warp 3.

    Zero extra mbarrier overhead (preserves stock's exact single ``bar_full``/``bar_empty`` loop,
    exact ``SplitKTactic(64,16,2,7)`` @ B64 and ``SplitKTactic(64,64,4,5,ao_rd=True)`` @ B128,
    and exact ``0-bit-diff``!), while hiding 100% of ``lat_uc_dirty`` sentinel re-arming inside
    Warp 3 during MMA + epilogue!
    """

    def __init__(self, *, tactic: _up_sk.SplitKTactic, hidden_dim: int = _HIDDEN_DIM, ao_rd: bool = False):
        super().__init__(tactic=tactic, hidden_dim=hidden_dim)
        self.ao_rd = bool(ao_rd)

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        bias: cute.Tensor,
        lat_uc_dirty_addr: Int64,
        lat_slot_m_addr: Int64,
        bi: Int32,
        dirty: Int32,
        stream: _cuda.CUstream,
    ):
        ab_dtype = a.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(a).mma_major_mode(),
            utils.LayoutEnum.from_tensor(b).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, mnk_tiler, ab_dtype, self.num_ab_stage
        )
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(),
            a,
            a_smem_layout,
            mnk_tiler,
            tiled_mma,
            (1, 1, 1, 1),
        )
        grid_m = cute.ceil_div(c.layout.shape[0], self.cta_m)
        grid_y = cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k
        self.kernel_shadow(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            b,
            c,
            bias,
            a_smem_layout_staged,
            lat_uc_dirty_addr,
            lat_slot_m_addr,
            bi,
            dirty,
            grid_m,
            grid_y,
        ).launch(
            grid=(grid_m, grid_y, c.layout.shape[2]),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=True,
        )

    @cute.experimental.kernel
    def kernel_shadow(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mBias: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        lat_uc_dirty_addr: Int64,
        lat_slot_m_addr: Int64,
        bi: Int32,
        dirty: Int32,
        grid_m: Int32,
        grid_y: Int32,
    ):
        stages = self.num_ab_stage
        ab_dtype = mB.element_type
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        if cutlass.const_expr(self.split_k > 1):
            split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            n_idx = block_idx[1] // self.split_k
        else:
            split_rank = Int32(0)
            n_idx = block_idx[1]
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype, cute.AddressSpace.smem, a_smem_layout_staged, alignment=_up_sk._AB_BUFFER_ALIGN_BYTES
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_up_sk._AB_BUFFER_ALIGN_BYTES,
        )
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        c_tiler_mn = (self.cta_m, self.cta_n)
        bar_full = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=_up_sk._MBARRIER_BYTES
        ).iterator
        bar_empty = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=_up_sk._MBARRIER_BYTES
        ).iterator
        bar_tma_epilog = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_up_sk._MBARRIER_BYTES
        ).iterator
        bar_mma_epilog = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_up_sk._MBARRIER_BYTES
        ).iterator
        bar_tmem_alloc = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_up_sk._MBARRIER_BYTES
        ).iterator
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=_up_sk._TMEM_POINTER_BYTES
        ).iterator
        staging = cute_ext.allocate(
            mC.element_type,
            cute.AddressSpace.smem,
            cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
            alignment=_up_sk._TRANSPOSE_ALIGN_BYTES,
        )
        if cutlass.const_expr(self.split_k > 1):
            mailbox = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout(self.mailbox_elements),
                alignment=_up_sk._MAILBOX_ALIGN_BYTES,
            )
            bar_reduce = cute_ext.allocate(
                cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_up_sk._MBARRIER_BYTES
            ).iterator
        else:
            mailbox = sA
            bar_reduce = bar_mma_epilog

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                if cutlass.const_expr(self.split_k > 1):
                    cute.arch.mbarrier_init(bar_reduce, 1)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        k_tile_count = cute.size(mB, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            gA = cute.local_tile(mA, cute.slice_(mnk_tiler, (None, 0, None)), (None, None, None))
            tCgA = tiled_mma.get_slice(0).partition_A(gA)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
            )
            self.dma_warp_a(
                bar_full,
                bar_empty,
                tma_atom_a,
                tAgA[(None, bidx, None, l_idx)],
                tAsA,
                cute.size_in_bytes(ab_dtype, cute.slice_(a_smem_layout_staged, (None, None, None, 0))),
                k_tile_start,
                k_tile_count,
            )
        elif warp_idx == 1:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                sB,
                cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_tile_start,
                k_tile_count,
                False,
            )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full,
                bar_empty,
                bar_mma_epilog,
                bar_tmem_alloc,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
            )
        elif warp_idx == 3:
            # Previously 100% IDLE Warp 3: shadow re-arm lat_uc[dirty] while MMA + epilogue run!
            # Wait for bar_tma_epilog? No! Slot `dirty = (bi + 2) & 3` is 2 slots behind `bi` and
            # already idle; start clearing right after griddepcontrol_wait() so we don't contend
            # with LatentPollFast or W_up TMA preload!
            cute.arch.griddepcontrol_wait()
            lane = cute.arch.lane_idx()
            gtid3 = (bidx * grid_y + block_idx[1]) * Int32(32) + lane
            nthr3 = grid_m * grid_y * Int32(32)
            clear_m = _ld_global_s32(lat_slot_m_addr + Int64(dirty) * Int64(4))
            if clear_m > Int32(_MAX_M_GROUP):
                clear_m = Int32(_MAX_M_GROUP)
            if clear_m < Int32(0):
                clear_m = Int32(0)
            clear_vecs = clear_m * Int32(_LAT_VECS_PER_ROW)
            for v in cutlass.range(gtid3, clear_vecs, nthr3, unroll=1):
                _lam.st_sentinel_v4(lat_uc_dirty_addr + Int64(v) * Int64(16))
            if gtid3 == Int32(0):
                _st_global_s32(lat_slot_m_addr + Int64(bi) * Int64(4), cute.size(mC, mode=[1]))
        elif warp_idx >= 4:
            self.epilog_warp(
                bar_tma_epilog,
                bar_mma_epilog,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.local_tile(mBias, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.arch.thread_idx()[0] - 128,
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                mailbox,
                bar_reduce,
                split_rank,
                staging,
                cute.size(mC, mode=[1]),
                n_idx,
                cute.size(mC, mode=[0]) - bidx * self.cta_m,
            )


@cute.experimental.jit
def _t3b_launch_shadow_up(
    gemm_op: cutlass.Constexpr,
    weight: cute.Tensor,
    tokens: cute.Tensor,
    shared: cute.Tensor,
    rows: Int32,
    output_multicast: Int64,
    lat_uc_dirty_addr: Int64,
    lat_slot_m_addr: Int64,
    bi: Int32,
    dirty: Int32,
    hidden_dim: cutlass.Constexpr,
    shard_dim: cutlass.Constexpr,
    max_m: cutlass.Constexpr,
    stream: _cuda.CUstream,
):
    k = cute.size(weight, mode=[1])
    m_a = cute.make_tensor(weight.iterator, cute.make_layout((shard_dim, k, 1), stride=(k, 1, 0)))
    m_b = cute.make_tensor(cute.make_ptr(BFloat16, tokens.iterator.toint(), cute.AddressSpace.gmem, assumed_align=32), cute.make_layout((rows, k, 1), stride=(k, 1, 0)))
    m_c = cute.make_tensor(
        cute.make_ptr(BFloat16, output_multicast, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout((shard_dim, rows, 1), stride=(1, hidden_dim, 0)),
    )
    m_s = cute.make_tensor(
        shared.iterator, cute.make_layout((shard_dim, max_m, 1), stride=(1, hidden_dim, 0))
    )
    gemm_op(m_a, m_b, m_c, m_s, lat_uc_dirty_addr, lat_slot_m_addr, bi, dirty, stream)


_T3B_SHADOW_COMPILED: dict = {}


def compile_t3b_shadow_up(
    tactic: _up_sk.SplitKTactic,
    device: torch.device,
    *,
    ao_rd: bool = False,
    shard_dim: int = _SHARD_DIM_TP8,
    max_m: int = _MAX_M_GROUP,
):
    key = (device.index, tactic, ao_rd, shard_dim, max_m)
    fn = _T3B_SHADOW_COMPILED.get(key)
    if fn is not None:
        return fn
    kernel = T3BShadowCleanSplitKGemm(tactic=tactic, hidden_dim=_HIDDEN_DIM, ao_rd=ao_rd)
    w = torch.empty((shard_dim, _LATENT_DIM), dtype=torch.bfloat16, device=device)
    t = torch.empty((max_m, _LATENT_DIM), dtype=torch.bfloat16, device=device)
    sh = torch.empty((max_m, _HIDDEN_DIM), dtype=torch.bfloat16, device=device)
    with torch.accelerator.device_index(device.index):
        fn = cute_ext.compile(
            _t3b_launch_shadow_up,
            kernel,
            from_dlpack(w, assumed_align=32),
            from_dlpack(t, assumed_align=32).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1)),
            from_dlpack(sh, assumed_align=32),
            Int32(max_m),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Int32(2),
            _HIDDEN_DIM,
            shard_dim,
            max_m,
            _cuda.CUstream(0),
        )
    _T3B_SHADOW_COMPILED[key] = fn
    return fn


# ---------------------------------------------------------------------------
# Kernel 2: T3BDirectSplitKUpProjKernel (5-Warp Batched MLP=2/4 Poll!)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class T3BUpTactic:
    mma_m: int
    mma_n: int
    split_k: int
    a_stages: int
    b_stages: int
    ao_rd: bool = True


TACTIC_B64_SK2 = T3BUpTactic(mma_m=64, mma_n=16, split_k=2, a_stages=11, b_stages=7, ao_rd=False)
TACTIC_B64 = T3BUpTactic(mma_m=64, mma_n=32, split_k=4, a_stages=7, b_stages=7, ao_rd=True)
TACTIC_B128 = T3BUpTactic(mma_m=64, mma_n=64, split_k=4, a_stages=7, b_stages=5, ao_rd=True)
TACTIC_B128_B4 = T3BUpTactic(mma_m=64, mma_n=64, split_k=4, a_stages=7, b_stages=4, ao_rd=True)


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _t3b_smem_bytes(tactic: T3BUpTactic, latent_dim: int = _LATENT_DIM) -> int:
    k_tiles_per_rank = (latent_dim // _CTA_K) // tactic.split_k
    need_a_empty = tactic.a_stages < k_tiles_per_rank

    cursor = _align_up(
        tactic.mma_m * _CTA_K * _up_sk._AB_ELEMENT_BYTES * tactic.a_stages,
        _up_sk._AB_BUFFER_ALIGN_BYTES,
    ) + tactic.mma_n * _CTA_K * _up_sk._AB_ELEMENT_BYTES * tactic.b_stages

    cursor = _align_up(cursor, _up_sk._MBARRIER_BYTES)
    n_bars = tactic.a_stages + (tactic.a_stages if need_a_empty else 0) + 2 * tactic.b_stages + 3
    cursor += n_bars * _up_sk._MBARRIER_BYTES
    cursor = _align_up(cursor, _up_sk._TMEM_POINTER_BYTES)
    cursor += _up_sk._TMEM_POINTER_BYTES
    cursor = (
        _align_up(cursor, _up_sk._TRANSPOSE_ALIGN_BYTES)
        + tactic.mma_m * tactic.mma_n * _up_sk._AB_ELEMENT_BYTES
    )

    if tactic.split_k == 1:
        return cursor

    epilog_threads = 128
    values_per_thread = (tactic.mma_m * tactic.mma_n) // epilog_threads
    if tactic.ao_rd:
        qv = values_per_thread // tactic.split_k
        mb_elems = tactic.split_k * epilog_threads * qv
    else:
        mb_elems = (tactic.split_k - 1) * epilog_threads * values_per_thread

    return (
        _align_up(
            _align_up(cursor, _up_sk._MAILBOX_ALIGN_BYTES) + mb_elems * _up_sk._FP32_BYTES,
            _up_sk._MBARRIER_BYTES,
        )
        + _up_sk._MBARRIER_BYTES
    )


class T3BDirectSplitKUpProjKernel:
    """Asymmetric-stage SplitK tcgen05 GEMM with optional 5-warp batched MLP=2/4 Lamport poll.

    ``in_kernel_poll=True``: Warps 3..7 (160 threads/CTA = 17,920 threads total) perform parallel
      batched-issue 1x Lamport polling (MLP=2 @ B64, MLP=4 @ B128 = 1 single latency round!)
      directly on ``lat_uc_cur``; Warp 3 clears ``lat_uc_dirty`` in the MMA/epilogue shadow.
    ``in_kernel_poll=False``: Standard PDL wait (``griddepcontrol_wait`` in Warp 1) for clean
      apples-to-apples benchmarking of asymmetric ``a_stages=7, b_stages=5`` + compact ``ao_rd``
      paired with ``LatentPollDrainKernel``.
    """

    def __init__(
        self,
        *,
        tactic: T3BUpTactic,
        hidden_dim: int = _HIDDEN_DIM,
        shard_dim: int = _SHARD_DIM_TP8,
        latent_dim: int = _LATENT_DIM,
        use_multicast_out: bool = True,
        launch_dep_mode: str = "a_last",  # "a_last" | "a_all" | "b" | "none"
        in_kernel_poll: bool = True,
        poll_sleep_ns: int = 0,
    ) -> None:
        if tactic.split_k not in (2, 4):
            raise ValueError(f"Expected split_k in (2, 4), got {tactic.split_k}")
        k_tiles_per_rank = (latent_dim // _CTA_K) // tactic.split_k
        if tactic.a_stages > k_tiles_per_rank:
            raise ValueError(f"a_stages={tactic.a_stages} > k_tiles_per_rank={k_tiles_per_rank}")
        raw_smem = _t3b_smem_bytes(tactic, latent_dim)
        if raw_smem > _SMEM_CAPACITY_BYTES:
            raise ValueError(
                f"Tactic {tactic} requires {raw_smem} B SMEM > capacity {_SMEM_CAPACITY_BYTES} B"
            )
        self.tactic = tactic
        self.hidden_dim = hidden_dim
        self.shard_dim = shard_dim
        self.latent_dim = latent_dim
        self.grid_m = (shard_dim + tactic.mma_m - 1) // tactic.mma_m  # 14
        self.k_row_vecs = latent_dim // 8  # 448
        self.k_slice_vecs = self.k_row_vecs // tactic.split_k  # 112 (sk4) or 224 (sk2)

        # 5 warps (Warps 3..7 = 160 threads/CTA) -> 14 * 160 = 2,240 threads per (n_idx, split_rank) group!
        self.poll_threads_cta = 160
        total_poll_grp = self.grid_m * self.poll_threads_cta  # 2240
        assert total_poll_grp % self.k_slice_vecs == 0
        self.poll_row_stride = total_poll_grp // self.k_slice_vecs  # 20 (sk4) or 10 (sk2)
        self.poll_batch = (tactic.mma_n + self.poll_row_stride - 1) // self.poll_row_stride  # 2 (@B64) or 4 (@B128)

        self.k_tiles_per_rank = k_tiles_per_rank
        self.need_a_empty = tactic.a_stages < k_tiles_per_rank
        self.smem_bytes = min(_align_up(raw_smem, 1024) + 1024, _SMEM_CAPACITY_BYTES)

        self.acc_dtype = cutlass.Float32
        self.cta_m = tactic.mma_m
        self.cta_n = tactic.mma_n
        self.cta_k = _CTA_K
        self.a_stages = tactic.a_stages
        self.b_stages = tactic.b_stages
        self.split_k = tactic.split_k
        self.ao_rd = bool(tactic.ao_rd)
        self.use_multicast_out = bool(use_multicast_out)
        self.launch_dep_mode = launch_dep_mode
        self.in_kernel_poll = bool(in_kernel_poll)
        self.poll_sleep_ns = int(poll_sleep_ns)

        self.threads_per_cta = 256
        self.epilog_threads = 128
        self.mma_tiler_mn = (tactic.mma_m, tactic.mma_n)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        self.cluster_shape = (1, tactic.split_k, 1)

        values_per_thread = (tactic.mma_m * tactic.mma_n) // self.epilog_threads
        self.values_per_thread = values_per_thread
        if self.ao_rd:
            self.ao_qv = values_per_thread // tactic.split_k
            self.ao_ng = self.ao_qv // 4
            self.mailbox_elements = tactic.split_k * self.epilog_threads * self.ao_qv
            self.expected_transaction_bytes = (
                (tactic.split_k - 1) * self.epilog_threads * self.ao_qv * _up_sk._FP32_BYTES
            )
        else:
            self.ao_qv = 0
            self.ao_ng = 0
            self.mailbox_elements = (tactic.split_k - 1) * self.epilog_threads * values_per_thread
            self.expected_transaction_bytes = self.mailbox_elements * _up_sk._FP32_BYTES

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        bias: cute.Tensor,
        lat_uc_dirty_addr: Int64,
        ready_cnt_cur_addr: Int64,
        ready_cnt_dirty_addr: Int64,
        lat_slot_m_addr: Int64,
        bi: Int32,
        dirty: Int32,
        stream: _cuda.CUstream,
    ):
        ab_dtype = a.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(a).mma_major_mode(),
            utils.LayoutEnum.from_tensor(b).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, mnk_tiler, ab_dtype, self.a_stages
        )
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(),
            a,
            a_smem_layout,
            mnk_tiler,
            tiled_mma,
            (1, 1, 1, 1),
        )
        n_tiles = cute.ceil_div(c.layout.shape[1], self.cta_n)
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            b,
            c,
            bias,
            a_smem_layout_staged,
            lat_uc_dirty_addr,
            ready_cnt_cur_addr,
            ready_cnt_dirty_addr,
            lat_slot_m_addr,
            bi,
            dirty,
            n_tiles,
        ).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                n_tiles * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=True,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        mBias: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        lat_uc_dirty_addr: Int64,
        ready_cnt_cur_addr: Int64,
        ready_cnt_dirty_addr: Int64,
        lat_slot_m_addr: Int64,
        bi: Int32,
        dirty: Int32,
        n_tiles: Int32,
    ):
        ab_dtype = mB.element_type
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        grp = n_idx * Int32(self.split_k) + split_rank

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            a_smem_layout_staged,
            alignment=_up_sk._AB_BUFFER_ALIGN_BYTES,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, self.b_stages),
            alignment=_up_sk._AB_BUFFER_ALIGN_BYTES,
        )

        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        c_tiler_mn = (self.cta_m, self.cta_n)

        bar_full_a = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.a_stages), alignment=_up_sk._MBARRIER_BYTES
        ).iterator
        if cutlass.const_expr(self.need_a_empty):
            bar_empty_a = cute_ext.allocate(
                cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.a_stages), alignment=_up_sk._MBARRIER_BYTES
            ).iterator
        else:
            bar_empty_a = bar_full_a
        bar_full_b = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.b_stages), alignment=_up_sk._MBARRIER_BYTES
        ).iterator
        bar_empty_b = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.b_stages), alignment=_up_sk._MBARRIER_BYTES
        ).iterator
        bar_tma_epilog = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_up_sk._MBARRIER_BYTES
        ).iterator
        bar_mma_epilog = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_up_sk._MBARRIER_BYTES
        ).iterator
        bar_tmem_alloc = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_up_sk._MBARRIER_BYTES
        ).iterator
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=_up_sk._TMEM_POINTER_BYTES
        ).iterator
        staging = cute_ext.allocate(
            mC.element_type,
            cute.AddressSpace.smem,
            cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
            alignment=_up_sk._TRANSPOSE_ALIGN_BYTES,
        )
        mailbox = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout(self.mailbox_elements),
            alignment=_up_sk._MAILBOX_ALIGN_BYTES,
        )
        bar_reduce = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_up_sk._MBARRIER_BYTES
        ).iterator

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(self.a_stages):
                    cute.arch.mbarrier_init(bar_full_a + i, 1)
                    if cutlass.const_expr(self.need_a_empty):
                        cute.arch.mbarrier_init(bar_empty_a + i, 1)
                for i in range(self.b_stages):
                    cute.arch.mbarrier_init(bar_full_b + i, 1)
                    cute.arch.mbarrier_init(bar_empty_b + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                cute.arch.mbarrier_init(bar_reduce, 1)

        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()

        k_tile_count = cute.size(mB, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count
        rows = cute.size(mC, mode=[1])

        cute.arch.cluster_wait()

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            gA = cute.local_tile(
                mA,
                cute.slice_(mnk_tiler, (None, 0, None)),
                (None, None, None),
            )
            tCgA = tiled_mma.get_slice(0).partition_A(gA)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            self.dma_warp_a(
                bar_full_a,
                bar_empty_a,
                tma_atom_a,
                tAgA[(None, bidx, None, l_idx)],
                tAsA,
                cute.size_in_bytes(
                    ab_dtype,
                    cute.slice_(a_smem_layout_staged, (None, None, None, 0)),
                ),
                k_tile_start,
                k_tile_count,
                bidx,
                n_idx,
                split_rank,
                n_tiles,
            )
        elif warp_idx == 1:
            self.dma_warp_b(
                bar_full_b,
                bar_empty_b,
                bar_tma_epilog,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                sB,
                cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_tile_start,
                k_tile_count,
                ready_cnt_cur_addr,
                grp,
            )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full_a,
                bar_empty_a,
                bar_full_b,
                bar_empty_b,
                bar_mma_epilog,
                bar_tmem_alloc,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
            )
        elif warp_idx >= 3:
            # 5-Warp Parallel Batched-Issue Polling (Warps 3..7 = 160 threads/CTA = 17,920 threads!)
            if cutlass.const_expr(self.in_kernel_poll):
                self._poll_5warp_batched(
                    mB.iterator.toint(),
                    ready_cnt_cur_addr,
                    bidx,
                    n_idx,
                    split_rank,
                    grp,
                    rows,
                    cute.arch.thread_idx()[0] - Int32(96),
                )
            if warp_idx == 3:
                if cutlass.const_expr(self.in_kernel_poll):
                    self._shadow_clean_warp3(
                        lat_uc_dirty_addr,
                        ready_cnt_dirty_addr,
                        lat_slot_m_addr,
                        bidx,
                        grp,
                        rows,
                        n_tiles,
                        bi,
                        dirty,
                    )
            else:
                self.epilog_warp(
                    bar_tma_epilog,
                    bar_mma_epilog,
                    bar_tmem_alloc,
                    tmem_base_ptr,
                    acc_layout,
                    cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                    cute.local_tile(mBias, c_tiler_mn, (bidx, n_idx, l_idx)),
                    cute.arch.thread_idx()[0] - 128,
                    mC.element_type,
                    utils.LayoutEnum.from_tensor(mC),
                    mailbox,
                    bar_reduce,
                    split_rank,
                    staging,
                    rows,
                    n_idx,
                    cute.size(mC, mode=[0]) - bidx * self.cta_m,
                )

    @cute.experimental.jit
    def _wait_bar(self, bar_ptr, phase):
        while _up_sk._mbarrier_test_wait_acquire_cta(bar_ptr.toint(), phase) == Int32(0):
            pass

    @cute.experimental.jit
    def _poll_5warp_batched(
        self,
        lat_uc_cur_addr: Int64,
        ready_cnt_cur_addr: Int64,
        bidx: Int32,
        n_idx: Int32,
        split_rank: Int32,
        grp: Int32,
        rows: Int32,
        poll_tid: Int32,
    ):
        row_start = n_idx * Int32(self.cta_n)
        live_rows = rows - row_start
        if live_rows > Int32(self.cta_n):
            live_rows = Int32(self.cta_n)
        if live_rows < Int32(0):
            live_rows = Int32(0)

        worker = bidx * Int32(self.poll_threads_cta) + poll_tid
        r0 = worker // Int32(self.k_slice_vecs)
        c0 = worker - r0 * Int32(self.k_slice_vecs)
        col_off_bytes = Int64(split_rank * Int32(self.k_slice_vecs) + c0) * Int64(16)
        row_stride_bytes = Int64(self.k_row_vecs * 16)
        base_addr = lat_uc_cur_addr + Int64(row_start + r0) * row_stride_bytes + col_off_bytes
        step_bytes = Int64(self.poll_row_stride) * row_stride_bytes

        # Batched parallel issue (MLP = poll_batch = 2 @ B64 or 4 @ B128 -> 1 single round-trip!)
        # Assign scalars inside dynamic if (valid scf.if results), append outside the if!
        w_vals = []
        for b in cutlass.range_constexpr(self.poll_batch):
            v0 = Int32(0)
            v1 = Int32(0)
            v2 = Int32(0)
            v3 = Int32(0)
            if r0 + Int32(b * self.poll_row_stride) < live_rows:
                v0, v1, v2, v3 = _lam.ld_volatile_v4(base_addr + Int64(b) * step_bytes)
            w_vals.append((v0, v1, v2, v3))
        stale_mask = Int32(0)
        for b in cutlass.range_constexpr(self.poll_batch):
            if r0 + Int32(b * self.poll_row_stride) < live_rows:
                if _lam.clean4(w_vals[b][0], w_vals[b][1], w_vals[b][2], w_vals[b][3]) == Int32(0):
                    stale_mask = stale_mask | Int32(1 << b)

        while stale_mask != Int32(0):
            if cutlass.const_expr(self.poll_sleep_ns > 0):
                _tr_mod.nanosleep(self.poll_sleep_ns)
            next_mask = Int32(0)
            for b in cutlass.range_constexpr(self.poll_batch):
                if (stale_mask & Int32(1 << b)) != Int32(0):
                    w = _lam.ld_volatile_v4(base_addr + Int64(b) * step_bytes)
                    if _lam.clean4(*w) == Int32(0):
                        next_mask = next_mask | Int32(1 << b)
            stale_mask = next_mask

        cute.arch.barrier(barrier_id=_POLL_BARRIER_ID, number_of_threads=self.poll_threads_cta)
        if poll_tid == Int32(0):
            _lam.red_release_add(ready_cnt_cur_addr + Int64(grp) * Int64(4), Int32(1))

    @cute.experimental.jit
    def _shadow_clean_warp3(
        self,
        lat_uc_dirty_addr: Int64,
        ready_cnt_dirty_addr: Int64,
        lat_slot_m_addr: Int64,
        bidx: Int32,
        grp: Int32,
        rows: Int32,
        n_tiles: Int32,
        bi: Int32,
        dirty: Int32,
    ):
        lane = cute.arch.lane_idx()
        groups_total = n_tiles * Int32(self.split_k)
        gtid3 = (bidx * groups_total + grp) * Int32(32) + lane
        nthr3 = Int32(self.grid_m) * groups_total * Int32(32)

        clear_m = _ld_global_s32(lat_slot_m_addr + Int64(dirty) * Int64(4))
        if clear_m > Int32(_MAX_M_GROUP):
            clear_m = Int32(_MAX_M_GROUP)
        if clear_m < Int32(0):
            clear_m = Int32(0)
        clear_vecs = clear_m * Int32(self.k_row_vecs)
        for v in cutlass.range(gtid3, clear_vecs, nthr3, unroll=1):
            _lam.st_sentinel_v4(lat_uc_dirty_addr + Int64(v) * Int64(16))

        if gtid3 < Int32(_MAX_GROUPS):
            _lam.st_u32(ready_cnt_dirty_addr + Int64(gtid3) * Int64(4), Int32(0))
        if gtid3 == Int32(0):
            _st_global_s32(lat_slot_m_addr + Int64(bi) * Int64(4), rows)

    @cute.experimental.jit
    def dma_warp_a(
        self,
        bar_full_a,
        bar_empty_a,
        tma_atom_a: cute.CopyAtom,
        tAgA_slice: cute.Tensor,
        tAsA: cute.Tensor,
        tx_bytes: cutlass.Constexpr,
        k_tile_start: Int32,
        k_tile_count: Int32,
        bidx: Int32,
        n_idx: Int32,
        split_rank: Int32,
        n_tiles: Int32,
    ):
        if cutlass.const_expr(not self.need_a_empty):
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_full_a + k_tile, tx_bytes)
                cute.copy(
                    tma_atom_a,
                    tAgA_slice[(None, k_tile_start + k_tile)],
                    tAsA[(None, k_tile)],
                    tma_bar_ptr=bar_full_a + k_tile,
                    cache_policy=Int64(_EVICT_FIRST),
                )
            if cutlass.const_expr(self.launch_dep_mode == "a_all"):
                cute.arch.griddepcontrol_launch_dependents()
            elif cutlass.const_expr(self.launch_dep_mode == "a_last"):
                if (
                    (bidx == Int32(self.grid_m - 1))
                    & (n_idx == n_tiles - Int32(1))
                    & (split_rank == Int32(self.split_k - 1))
                ):
                    cute.arch.griddepcontrol_launch_dependents()
        else:
            stages = self.a_stages
            empty_phase = Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % stages
                self._wait_bar(bar_empty_a + stage, empty_phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_full_a + stage, tx_bytes)
                cute.copy(
                    tma_atom_a,
                    tAgA_slice[(None, k_tile_start + k_tile)],
                    tAsA[(None, stage)],
                    tma_bar_ptr=bar_full_a + stage,
                    cache_policy=Int64(_EVICT_FIRST),
                )
                if cutlass.const_expr(self.launch_dep_mode == "a_all"):
                    if k_tile == Int32(stages - 1):
                        cute.arch.griddepcontrol_launch_dependents()
                elif cutlass.const_expr(self.launch_dep_mode == "a_last"):
                    if k_tile == Int32(stages - 1):
                        if (
                            (bidx == Int32(self.grid_m - 1))
                            & (n_idx == n_tiles - Int32(1))
                            & (split_rank == Int32(self.split_k - 1))
                        ):
                            cute.arch.griddepcontrol_launch_dependents()
                if stage == stages - 1:
                    empty_phase = empty_phase ^ 1
            for tail in cutlass.range(stages, unroll=1):
                stage = (tail + k_tile_count) % stages
                self._wait_bar(bar_empty_a + stage, empty_phase)
                if stage == stages - 1:
                    empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def dma_warp_b(
        self,
        bar_full_b,
        bar_empty_b,
        bar_tma_epilog,
        g_tile: cute.Tensor,
        s_tile: cute.Tensor,
        cta_v_map: cute.Layout,
        k_tile_start: Int32,
        k_tile_count: Int32,
        ready_cnt_cur_addr: Int64,
        grp: Int32,
    ):
        if cutlass.const_expr(self.in_kernel_poll):
            if cute.arch.lane_idx() == Int32(0):
                cnt_addr = ready_cnt_cur_addr + Int64(grp) * Int64(4)
                while _lam.ld_acquire_u32(cnt_addr) < Int32(self.grid_m):
                    pass
                _fence_proxy_async_global()
            cute.arch.sync_warp()
        else:
            cute.arch.griddepcontrol_wait()

        stages = self.b_stages
        empty_phase = Int32(1)
        tx_bytes_b = cute.size_in_bytes(
            s_tile.element_type,
            cute.slice_(s_tile.layout, (None, None, None, 0)),
        )
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            self._wait_bar(bar_empty_b + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar_full_b + stage, tx_bytes_b)
            cute_ext.tma_load(
                g_tile[None, None, k_tile_start + k_tile],
                s_tile[None, None, None, stage],
                (bar_full_b + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

        cute.arch.mbarrier_arrive(bar_tma_epilog)
        if cutlass.const_expr(self.launch_dep_mode == "b"):
            cute.arch.griddepcontrol_launch_dependents()

        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            self._wait_bar(bar_empty_b + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self,
        bar_full_a,
        bar_empty_a,
        bar_full_b,
        bar_empty_b,
        bar_mma_epilog,
        bar_tmem_alloc,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        mma_inst_tile_k: cutlass.Constexpr,
        k_tile_count: Int32,
    ):
        num_tmem_cols = max(32, 1 << (self.cta_n - 1).bit_length())
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        full_phase_a = Int32(0)
        full_phase_b = Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            a_stage = k_tile % self.a_stages if cutlass.const_expr(self.need_a_empty) else k_tile
            b_stage = k_tile % self.b_stages
            self._wait_bar(bar_full_a + a_stage, full_phase_a)
            self._wait_bar(bar_full_b + b_stage, full_phase_b)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            for k_block in range(mma_inst_tile_k):
                if k_block == 0:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                else:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, True)
                cute_ext.dot(
                    mma_atom,
                    cute.append_ones(sA[None, None, k_block, a_stage], up_to_rank=3),
                    cute.append_ones(sB[None, None, k_block, b_stage], up_to_rank=3),
                    accumulator,
                )
            with cute.arch.elect_one():
                if cutlass.const_expr(self.need_a_empty):
                    tcgen05.commit(bar_empty_a + a_stage, None, self.cta_group)
                tcgen05.commit(bar_empty_b + b_stage, None, self.cta_group)
            if cutlass.const_expr(self.need_a_empty):
                if a_stage == self.a_stages - 1:
                    full_phase_a = full_phase_a ^ 1
            if b_stage == self.b_stages - 1:
                full_phase_b = full_phase_b ^ 1

        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        self._wait_bar(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        self._wait_bar(bar_tmem_alloc, 1)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_tma_epilog,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        gBias_tile: cute.Tensor,
        epi_tid: Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        mailbox,
        bar_reduce,
        split_rank: Int32,
        staging: cute.Tensor,
        rows: Int32,
        n_idx: Int32,
        m_valid: Int32,
    ):
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        self._wait_bar(bar_tmem_alloc, 0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)

        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]

        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                c_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(c_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        bias_dtype = gBias_tile.element_type
        rBias = cute_ext.allocate(bias_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        rBiasAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)

        bias_rank = Int32(_up_sk.OWNER_RANK)
        if cutlass.const_expr(self.ao_rd):
            bias_rank = split_rank
        if split_rank == bias_rank:
            self._wait_bar(bar_tma_epilog, 0)
            cute_ext.partition_and_copy(
                cute.make_tiled_copy_D(
                    cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), bias_dtype),
                    tiled_copy_t2r,
                ).get_slice(epi_tid),
                cute.flat_divide(gBias_tile, epi_tile)[None, None, 0, 0],
                rBias,
            )
            rBiasAcc.store(rBias.load().to(self.acc_dtype))

        self._wait_bar(bar_mma_epilog, 0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        if cutlass.const_expr(self.ao_rd):
            assert cute.size(rmem_layout) == self.values_per_thread
            qv = self.ao_qv
            ng = self.ao_ng
            slot = self.epilog_threads * qv
            if epi_tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, self.expected_transaction_bytes)
            mine = split_rank * Int32(slot)
            for q in cutlass.range_constexpr(self.split_k):
                for g in cutlass.range_constexpr(ng):
                    v = q * qv + g * 4
                    dst = mailbox.iterator + mine + Int32(g * self.epilog_threads * 4) + epi_tid * 4
                    if split_rank == Int32(q):
                        _up_sk._st_shared_f32x4(dst, rAcc[v], rAcc[v + 1], rAcc[v + 2], rAcc[v + 3])
                    else:
                        _up_sk._store_shared_remote_v4(
                            rAcc[v], rAcc[v + 1], rAcc[v + 2], rAcc[v + 3], dst, bar_reduce, Int32(q)
                        )
            while _lam.mbarrier_test_wait_acquire_cluster(bar_reduce.toint(), Int32(0)) == 0:
                pass
            sums = [None] * qv
            for src_rank in cutlass.range_constexpr(self.split_k):
                for g in cutlass.range_constexpr(ng):
                    w = _up_sk._load_shared_f32x4(
                        mailbox.iterator
                        + Int32(src_rank * slot + g * self.epilog_threads * 4)
                        + epi_tid * 4
                    )
                    for j in cutlass.range_constexpr(4):
                        k = g * 4 + j
                        sums[k] = w[j] if src_rank == 0 else sums[k] + w[j]
            for q in cutlass.range_constexpr(self.split_k):
                if split_rank == Int32(q):
                    for k in cutlass.range_constexpr(qv):
                        rAcc[q * qv + k] = sums[k]
        else:
            values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
            values_per_peer = cutlass.const_expr(self.epilog_threads * values_per_thread)
            group_stride = cutlass.const_expr(self.epilog_threads * 4)
            if split_rank != _up_sk.OWNER_RANK:
                for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                    _up_sk._store_shared_remote_v4(
                        rAcc[value_idx],
                        rAcc[value_idx + 1],
                        rAcc[value_idx + 2],
                        rAcc[value_idx + 3],
                        mailbox.iterator
                        + (split_rank - Int32(1)) * values_per_peer
                        + (value_idx // 4) * group_stride
                        + epi_tid * 4,
                        bar_reduce,
                        Int32(_up_sk.OWNER_RANK),
                    )
            else:
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_reduce, self.expected_transaction_bytes
                    )
                while _lam.mbarrier_test_wait_acquire_cluster(bar_reduce.toint(), Int32(0)) == 0:
                    pass
                for peer in cutlass.range_constexpr(self.split_k - 1):
                    for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                        partials = _up_sk._load_shared_f32x4(
                            mailbox.iterator
                            + peer * values_per_peer
                            + (value_idx // 4) * group_stride
                            + epi_tid * 4
                        )
                        for lane_value in cutlass.range_constexpr(4):
                            rAcc[value_idx + lane_value] = (
                                rAcc[value_idx + lane_value] + partials[lane_value]
                            )

        store_rank = Int32(_up_sk.OWNER_RANK)
        if cutlass.const_expr(self.ao_rd):
            store_rank = split_rank
        if split_rank == store_rank:
            fused = (rAcc.load().to(c_dtype).to(self.acc_dtype) + rBiasAcc.load()).to(c_dtype)
            fused = cute.where(fused == cute.zeros_like(fused), cute.zeros_like(fused), fused)
            rD.store(fused)
            cute_ext.partition_and_copy(thr_t2r, rD, staging)
            cute.arch.barrier(barrier_id=_EPILOG_BARRIER_ID, number_of_threads=self.epilog_threads)
            chunks_per_token = self.cta_m // 8
            total_chunks = self.cta_n * chunks_per_token
            out_base = gD_tile.iterator.toint()
            if cutlass.const_expr(self.ao_rd):
                chunks_per_rank = total_chunks // self.split_k
                if epi_tid < Int32(chunks_per_rank):
                    chunk = epi_tid + split_rank * Int32(chunks_per_rank)
                    token = chunk // Int32(chunks_per_token)
                    column = (chunk - token * Int32(chunks_per_token)) * Int32(8)
                    if n_idx * Int32(self.cta_n) + token < rows and column < m_valid:
                        dst_addr = (
                            out_base
                            + (Int64(token) * Int64(self.hidden_dim) + Int64(column)) * Int64(2)
                        )
                        packed = _up_sk._load_shared_u32x4(
                            staging.iterator + token * Int32(self.cta_m) + column
                        )
                        if cutlass.const_expr(self.use_multicast_out):
                            stmc_bf16x8(dst_addr, packed)
                        else:
                            _st_global_bf16x8(dst_addr, packed)
            else:
                for i in cutlass.range_constexpr(
                    (total_chunks + self.epilog_threads - 1) // self.epilog_threads
                ):
                    chunk = epi_tid + Int32(i * self.epilog_threads)
                    token = chunk // Int32(chunks_per_token)
                    column = (chunk - token * Int32(chunks_per_token)) * Int32(8)
                    if (
                        chunk < Int32(total_chunks)
                        and n_idx * Int32(self.cta_n) + token < rows
                        and column < m_valid
                    ):
                        dst_addr = (
                            out_base
                            + (Int64(token) * Int64(self.hidden_dim) + Int64(column)) * Int64(2)
                        )
                        packed = _up_sk._load_shared_u32x4(
                            staging.iterator + token * Int32(self.cta_m) + column
                        )
                        if cutlass.const_expr(self.use_multicast_out):
                            stmc_bf16x8(dst_addr, packed)
                        else:
                            _st_global_bf16x8(dst_addr, packed)


@cute.experimental.jit
def _t3b_launch_up(
    gemm_op: cutlass.Constexpr,
    weight: cute.Tensor,
    lat_uc_cur: cute.Tensor,
    shared: cute.Tensor,
    rows: Int32,
    output_multicast: Int64,
    lat_uc_dirty_addr: Int64,
    ready_cnt_cur_addr: Int64,
    ready_cnt_dirty_addr: Int64,
    lat_slot_m_addr: Int64,
    bi: Int32,
    dirty: Int32,
    hidden_dim: cutlass.Constexpr,
    shard_dim: cutlass.Constexpr,
    max_m: cutlass.Constexpr,
    stream: _cuda.CUstream,
):
    k = cute.size(weight, mode=[1])
    m_a = cute.make_tensor(weight.iterator, cute.make_layout((shard_dim, k, 1), stride=(k, 1, 0)))
    m_b = cute.make_tensor(lat_uc_cur.iterator, cute.make_layout((rows, k, 1), stride=(k, 1, 0)))
    m_c = cute.make_tensor(
        cute.make_ptr(BFloat16, output_multicast, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout((shard_dim, rows, 1), stride=(1, hidden_dim, 0)),
    )
    m_s = cute.make_tensor(
        shared.iterator, cute.make_layout((shard_dim, max_m, 1), stride=(1, hidden_dim, 0))
    )
    gemm_op(
        m_a,
        m_b,
        m_c,
        m_s,
        lat_uc_dirty_addr,
        ready_cnt_cur_addr,
        ready_cnt_dirty_addr,
        lat_slot_m_addr,
        bi,
        dirty,
        stream,
    )


_T3B_UP_COMPILED: dict = {}
_T3B_TR_COMPILED: dict = {}


def compile_t3b_up(
    tactic: T3BUpTactic,
    device: torch.device,
    *,
    shard_dim: int = _SHARD_DIM_TP8,
    max_m: int = _MAX_M_GROUP,
    use_multicast_out: bool = True,
    launch_dep_mode: str = "a_last",
    in_kernel_poll: bool = True,
    poll_sleep_ns: int = 0,
):
    key = (
        device.index,
        tactic,
        shard_dim,
        max_m,
        use_multicast_out,
        launch_dep_mode,
        in_kernel_poll,
        poll_sleep_ns,
    )
    fn = _T3B_UP_COMPILED.get(key)
    if fn is not None:
        return fn
    kernel = T3BDirectSplitKUpProjKernel(
        tactic=tactic,
        hidden_dim=_HIDDEN_DIM,
        shard_dim=shard_dim,
        latent_dim=_LATENT_DIM,
        use_multicast_out=use_multicast_out,
        launch_dep_mode=launch_dep_mode,
        in_kernel_poll=in_kernel_poll,
        poll_sleep_ns=poll_sleep_ns,
    )
    w = torch.empty((shard_dim, _LATENT_DIM), dtype=torch.bfloat16, device=device)
    lat = torch.empty((max_m, _LATENT_DIM), dtype=torch.bfloat16, device=device)
    sh = torch.empty((max_m, _HIDDEN_DIM), dtype=torch.bfloat16, device=device)
    with torch.accelerator.device_index(device.index):
        fn = cute_ext.compile(
            _t3b_launch_up,
            kernel,
            from_dlpack(w, assumed_align=32),
            from_dlpack(lat, assumed_align=32).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1)),
            from_dlpack(sh, assumed_align=32),
            Int32(max_m),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Int32(2),
            _HIDDEN_DIM,
            shard_dim,
            max_m,
            _cuda.CUstream(0),
        )
    _T3B_UP_COMPILED[key] = fn
    return fn


def compile_t3b_topk_reduce(
    device: torch.device,
    *,
    has_topk_score: bool = True,
    rms_cluster: int = 2,
    outlive_producer: bool = False,
    early_pdl: bool = True,
    use_multicast_push: bool = True,
    l6_fast: bool = True,
    idx_dtype: torch.dtype = torch.int32,
):
    key = (
        device.index,
        has_topk_score,
        rms_cluster,
        outlive_producer,
        early_pdl,
        use_multicast_push,
        l6_fast,
        idx_dtype,
    )
    fn = _T3B_TR_COMPILED.get(key)
    if fn is not None:
        return fn
    op = T3BTopkReduceDirectMcast(
        hidden=_LATENT_DIM,
        num_topk=16,
        num_experts=896,
        rms_cluster=rms_cluster,
        outlive_producer=outlive_producer,
        early_pdl=early_pdl,
        use_multicast_push=use_multicast_push,
        l6_fast=l6_fast,
    )
    cq = torch.empty((16, 16, _LATENT_DIM), dtype=torch.bfloat16, device=device)
    scr = torch.empty((16, 16), dtype=torch.float32, device=device) if has_topk_score else None
    idx = torch.empty((16, 16), dtype=idx_dtype, device=device)
    rw = torch.empty((_LATENT_DIM,), dtype=torch.bfloat16, device=device)

    @cute.jit
    def _wrap_weighted(cq_t, scr_t, idx_t, rw_t, eps, mc, m_own, tp_r, st):
        op.launch_direct(cq_t, scr_t, idx_t, rw_t, eps, mc, m_own, tp_r, st)

    @cute.jit
    def _wrap_unweighted(cq_t, idx_t, rw_t, eps, mc, m_own, tp_r, st):
        op.launch_direct(cq_t, None, idx_t, rw_t, eps, mc, m_own, tp_r, st)

    with torch.accelerator.device_index(device.index):
        cq_d = from_dlpack(cq, assumed_align=32).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2))
        idx_d = from_dlpack(idx, assumed_align=16).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
        rw_d = from_dlpack(rw, assumed_align=16)
        if has_topk_score:
            scr_d = from_dlpack(scr, assumed_align=16).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
            fn = cute.compile(
                _wrap_weighted,
                cq_d,
                scr_d,
                idx_d,
                rw_d,
                Float32(1e-5),
                Int64(1 << 20),
                Int32(16),
                Int32(0),
                _cuda.CUstream(0),
            )
        else:
            fn = cute.compile(
                _wrap_unweighted,
                cq_d,
                idx_d,
                rw_d,
                Float32(1e-5),
                Int64(1 << 20),
                Int32(16),
                Int32(0),
                _cuda.CUstream(0),
            )
    _T3B_TR_COMPILED[key] = fn
    return fn


class T3BEp64TailRunner:
    """Default-OFF (``TLLM_K31_T3B_TAIL_FUSE=1``) verified winning ``v4_c128`` EP64 MoE tail runner.

    Pipeline (exact ``0-bit-diff`` at both B=64 and B=128, 5x NaN-CG PASS, 12-step Var-M ring PASS):
      1. ``T3BTopkReduceDirectMcast(early_pdl=True)``: pushes sanitized BF16 directly from registers
         to ``lat_mc[bi]`` (eliminates ``y_owner`` GMEM write/readback & ``LatentMcastAG`` push).
      2. ``LatentPollFastKernel(ctas=128, copy_to_y_grp=False, early_pdl=True)``: 32,768-thread
         1-2 round Lamport drain with ZERO ``y_grp_buf`` copy and ZERO critical-path dirty clearing.
      3. ``T3BShadowCleanSplitKGemm``: stock single-mbarrier ``(64,16,2,7)`` @ B=64 &
         ``(64,64,4,5,ao_rd=True)`` @ B=128 reading ``lat_uc[bi]`` directly via TMA, while
         previously idle Warp 3 re-arms ``lat_uc[dirty]`` and updates ``lat_slot_m[bi]`` in the
         shadow of MMA + epilogue (0 us critical path).
    """

    def __init__(
        self,
        up_ag,
        device: torch.device,
        *,
        has_topk_score: bool = True,
        rms_cluster: int = 2,
        outlive_producer: bool = False,
        early_pdl: bool = True,
        poll_ctas: int = 128,
        copy_to_y_grp: bool = False,
        ao_rd_b128: bool = True,
    ) -> None:
        up_ag.ensure_shard8()
        self.up_ag = up_ag
        self.device = device
        self.tp_rank = int(up_ag.tp_rank)
        self.has_topk_score = bool(has_topk_score)
        self.copy_to_y_grp = bool(copy_to_y_grp)

        self.fn_tr = compile_t3b_topk_reduce(
            device,
            has_topk_score=has_topk_score,
            rms_cluster=rms_cluster,
            outlive_producer=outlive_producer,
            early_pdl=early_pdl,
            use_multicast_push=True,
            l6_fast=True,
        )
        self.fn_poll_fast = compile_latent_poll_fast(copy_to_y_grp, True, poll_ctas, device.index)
        self.fn_up_b64 = compile_t3b_shadow_up(
            _up_sk.SplitKTactic(64, 16, 2, 7),
            device,
            ao_rd=False,
            shard_dim=_SHARD_DIM_TP8,
            max_m=_MAX_M_GROUP,
        )
        self.fn_up_b128 = compile_t3b_shadow_up(
            _up_sk.SplitKTactic(64, 64, 4, 5),
            device,
            ao_rd=ao_rd_b128,
            shard_dim=_SHARD_DIM_TP8,
            max_m=_MAX_M_GROUP,
        )
        self.fn_up_b256 = (
            compile_t3b_shadow_up(
                _up_sk.SplitKTactic(64, 32, 1, 8),
                device,
                ao_rd=False,
                shard_dim=_SHARD_DIM_TP8,
                max_m=_MAX_M_GROUP,
            )
            if _environment.get("TLLM_K31_T5_B256_UP_1WAVE", "0").strip() == "1"
            else None
        )

    def run_tail(
        self,
        combine_ll: torch.Tensor,
        topk_score: Optional[torch.Tensor],
        topk_indices: torch.Tensor,
        rms_weight: torch.Tensor,
        rms_eps: float,
        w_up_shard: torch.Tensor,
        shared_col: torch.Tensor,
        *,
        slot: int,
        m_group: int,
    ) -> torch.Tensor:
        bi = slot & 3
        dirty = (bi + 2) & 3
        m_own = int(combine_ll.shape[0])
        st = _cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)

        cq_d = from_dlpack(combine_ll.detach(), assumed_align=32).mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1, 2)
        )
        idx_d = from_dlpack(topk_indices.detach(), assumed_align=16).mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1)
        )
        rw_d = from_dlpack(rms_weight.detach(), assumed_align=16)

        if self.has_topk_score:
            scr_d = from_dlpack(topk_score.detach(), assumed_align=16).mark_compact_shape_dynamic(
                mode=0, stride_order=(0, 1)
            )
            self.fn_tr(
                cq_d,
                scr_d,
                idx_d,
                rw_d,
                Float32(rms_eps),
                Int64(self.up_ag._lat_mc[bi]),
                Int32(m_own),
                Int32(self.tp_rank),
                st,
            )
        else:
            self.fn_tr(
                cq_d,
                idx_d,
                rw_d,
                Float32(rms_eps),
                Int64(self.up_ag._lat_mc[bi]),
                Int32(m_own),
                Int32(self.tp_rank),
                st,
            )

        self.fn_poll_fast(
            Int64(int(self.up_ag._lat_uc[bi].data_ptr())),
            Int64(int(self.up_ag._y_grp_buf.data_ptr())),
            Int32(m_group),
            st,
        )
        b_in = self.up_ag._y_grp_buf[:m_group] if self.copy_to_y_grp else self.up_ag._lat_uc[bi][0, :m_group]
        if m_group <= 64:
            cfn = self.fn_up_b64
        elif m_group > 128 and self.fn_up_b256 is not None:
            from vllm.k31_genphase.support import logger as _t5_t3b_logger
            _t5_t3b_logger.info_once(
                f"[K31-T5] T5_B256_UP_1WAVE engaged (112-CTA 64x32 sk=1 s=8, 0-bit-diff, M_group={m_group})",
                key="k31_t5_b256_up_1wave",
            )
            cfn = self.fn_up_b256
        else:
            cfn = self.fn_up_b128
        mc_col = self.up_ag._mb_mc[bi] + self.tp_rank * _SHARD_DIM_TP8 * 2
        cfn(
            from_dlpack(w_up_shard.detach(), assumed_align=32),
            from_dlpack(b_in.detach(), assumed_align=32).mark_compact_shape_dynamic(
                mode=0, stride_order=(0, 1)
            ),
            from_dlpack(shared_col.detach(), assumed_align=32),
            Int32(m_group),
            Int64(mc_col),
            Int64(int(self.up_ag._lat_uc[dirty].data_ptr())),
            Int64(int(self.up_ag._lat_slot_m.data_ptr())),
            Int32(bi),
            Int32(dirty),
            st,
        )
        return self.up_ag._mb_uc[bi][0, :m_group, :]
