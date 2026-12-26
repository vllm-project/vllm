# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from FlashInfer v0.7.0.post1 (Apache-2.0):
# flashinfer/gemm/kernels/dense_bf16_gemm_sm100_splitk.py
# ruff: noqa: E501
"""K7 pair core for PK7 (`cutedsl/gemm/k7_bf.py`, imported by
`pk7.py` only; the DEP decode projections keep `k7_bf.py`). Original docstring:

K7 (decode GEMMs at 6-384 rows): `SplitKGemm` below with every row of a decode step in one
token tile (MMA-N up to 256), a configurable K tile (64 / 128), any split (K tiles distributed
floor/ceil over the cluster) and a subtiled epilogue whose 32-column subtiles are reduced by
their owner CTA (owner = subtile % split; mailbox: the owned subtiles only), so wide token tiles
fit next to the pipeline. Arithmetic unchanged: exact FP32 K slices, peers summed in cluster-rank
order by the owner, rounded once (`residual`: + an FP32-upcast BF16 residual before the rounding).

Derived from (the docstring of the original follows):

FlashInfer 0.7.0.post1 `SplitKDenseGemmKernel` (`dense_bf16_gemm_sm100_splitk`)
reduced to our use (PDL, no bias) with the weight (kernel-A) TMA issued through a
device tensor map with an L2 evict_first policy, and its synchronization fixed: the
owner waits for the peers' `st.async` partials at `.acquire.cluster`; the MMA warp
waits for TMEM-pointer phase 0 before its release arrival (else its phase-1 wait can
pass before the epilogue has read TMEM); `tcgen05.fence::*_thread_sync` around
every mbarrier hand-off of tcgen05 work.

Each cluster rank accumulates an exact K slice in FP32; peers publish partials to
rank 0 through DSMEM, which reduces, casts and stores once. Kernel-M carries public N
and kernel-N public M."""

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import dsl_user_op
from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import (
    _store_shared_remote_v4,
)

CTA_K, ATOM_K = 128, 64  # K per tile; K per 128-byte swizzle atom (one A box)

__all__ = ["K7Tactic", "K7SplitKGemm"]


from dataclasses import dataclass


@dataclass(frozen=True)
class K7Tactic:
    mma_m: int  # weight rows per CTA (64 / 128)
    mma_n: int  # token tile (8 .. 256, multiple of 8; >= 32: multiple of 32 for subtiles)
    split_k: int  # cluster size along K (1 .. 8)
    ab_stages: int
    cta_k: int = 64  # K per pipeline stage (64 or 128)
    residual: bool = False  # out = rows @ W^T + residual (BF16 residual, FP32 add, one rounding)
    # DEP-FRONT K7-ML: weight boxes issued round-robin from this many lanes of the weight warp (1 = one elected
    # lane, the original). Same boxes, same barriers, same MMA order: bitwise for any value.
    wlanes: int = 1
    # MOE-FRONT2 (opt-in K31_K7_ALIAS=1, split > 1): the split-K reduce mailbox aliases the A / B pipeline stages
    # (dead once the CTA's last MMA completed; peers store only after a cluster-wide 'stages free' mbarrier), so the
    # pipeline gets the whole SMEM: 3 -> 5 stages at 192 token rows split 4, 2 -> 5 at split 8. Same K slices, same
    # partials, same owner-side reduction order: bitwise vs alias=False.
    alias: bool = False
    # MOE-FRONT2 (opt-in K31_K7_DYNEPI=1, split > 1): the epilogue's subtile loop is a runtime loop (one copy of the
    # peer-send / owner-reduce code instead of one per subtile: 5-6 copies at 160-192-token tiles thrash the instruction
    # cache; FR3's quant epilogue makes it +13-15 us). Same subtile order, same arithmetic: bitwise.
    dyn_epi: bool = False
    # K7-LAT (opt-in K31_K7_PAIR=1, mma_m 128): a cta_group::2 pair of CTAs per (256 weight rows, K slice): the pair
    # runs one M 256 x N mma_n tcgen05 MMA (issued by the even CTA), each CTA holding its own 128 weight rows and HALF
    # of the token tile, so the activation tile is streamed once per 256 weight rows instead of once per 128. Cluster
    # (2, split, 1): split-K peers are the CTAs with the same pair index. Same K slices, same K order, same partials
    # and owner-side order as pair=False (bitwise by test).
    pair: bool = False
    # K7-LAT bench-only: %globaltimer stamps per CTA into the `bias` operand's memory (8 x u64 at 64 B * cta):
    # 0 entry, 1 weight loads issued, 2 first stage full (MMA), 3 last stage full (MMA), 4 accumulator ready (epi),
    # 5 stages free (alias), 6 epilogue done, 7 activation PDL wait released. Off (default): no code.
    trace: bool = False
    # K7-LAT (opt-in K31_K7_EPIFIX=<bits>, split > 1): split-K epilogue protocol, timing only (same adds, same order):
    # 1: every rank visits all its non-owned subtiles before its owned block also when nsub % split != 0 (the 160
    #    tile at split 4: rank 2 used to send subtile 0 after its own reduction, a wait chain into rank 0);
    # 2: alias: per-owner 'stages free' flags (a sender waits only for the owner it stores into) instead of a
    #    cluster-wide barrier before the first store (t5: no gain, slower at the 192 tile);
    # 4: alias: one fence.acq_rel.cluster, then relaxed remote 'stages free' arrivals (the split release.cluster
    #    arrivals cost ~1.1-1.2 us per CTA, t5 trace).
    epifix: int = 0
    # SEG-A (opt-in K31_K7_NOHINT=1): weight (A) TMA loads without the L2 evict_first cache hint. Same boxes, same
    # barriers, same MMA order: bitwise. On the lm_head stream evict_first costs 3-4 %
    # of the stream rate (6.53 -> 6.76-6.81 TB/s without it).
    whint: int = 0
    # STREAM-1 (bench / opt-in): tile-contiguous weight W' = [N / 128, K / 64, 128, 64] (pk7.tile_contiguous; every
    # {64, 128} box one contiguous 16 KB run, same SMEM image: bitwise). The A map must be over W'.view(-1, 64)
    # (K7BfProjection(tc_weight=...)); the kernel's A tensor stays the [N, K] shape carrier.
    wtc: int = 0

    @property
    def b_rows(self):
        """Token rows of B held per CTA (half the tile in a pair)."""
        return self.mma_n // 2 if self.pair else self.mma_n

    @property
    def epi_n(self):
        if self.mma_m == 128 and self.mma_n % 32 == 0 and self.mma_n > 32:
            return 32
        return self.mma_n

    @property
    def subtiles(self):
        return self.mma_n // self.epi_n

    @property
    def owned(self):
        return -(-self.subtiles // self.split_k)

    def mailbox_elements(self):
        if self.split_k == 1:
            return 0
        return (self.split_k - 1) * self.owned * self.mma_m * self.epi_n

    def smem_bytes(self):
        ab = (self.mma_m + self.b_rows) * self.cta_k * 2 * self.ab_stages
        if self.alias and self.split_k > 1:
            return max(ab, 4 * self.mailbox_elements()) + 2048
        return ab + 4 * self.mailbox_elements() + 2048


SMEM_CAPACITY = 232448


def k7_stages(mma_m, mma_n, split, cta_k=64, cap=8, alias=False, pair=False):
    """The deepest pipeline that fits next to the reduce mailbox (alias: in the whole SMEM; the stages must then
    also hold the mailbox). pair: B stages hold half the token tile."""
    t = K7Tactic(mma_m, mma_n, split, 1, cta_k)
    per = (mma_m + (mma_n // 2 if pair else mma_n)) * cta_k * 2
    if alias and split > 1:
        st = max(2, min(cap, (SMEM_CAPACITY - 4096) // per))
        assert st * per >= 4 * t.mailbox_elements(), "K7 alias: the stages cannot hold the mailbox"
        return st
    return max(2, min(cap, (SMEM_CAPACITY - 4 * t.mailbox_elements() - 4096) // per))


def _asm(code, constraints, operands, loc, ip):
    llvm.inline_asm(
        None, operands, code, constraints, has_side_effects=True,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )  # fmt: skip


@dsl_user_op
def _acquire_tensor_map(tensor_map, *, loc=None, ip=None):
    code = "fence.proxy.tensormap::generic.acquire.sys [$0], 128; "
    _asm(code + "prefetch.tensormap [$0];", "l", [tensor_map.ir_value()], loc, ip)


@dsl_user_op
def _tma_load_evict_first(smem, mbar, tensor_map, k0, row0, *, loc=None, ip=None):
    """One {64, rows} box of A at (k0, row0), L2 evict_first."""
    code = "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
    code += "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx"
    code += "::bytes.L2::cache_hint [$0], [$1, {$2, $3}], [$4], pol; }"
    operands = [smem.toint().ir_value(), tensor_map.ir_value(), k0.ir_value()]
    operands += [row0.ir_value(), mbar.toint().ir_value()]
    _asm(code, "r,l,r,r,r", operands, loc, ip)


@dsl_user_op
def _tma_load_evict_first_pair(smem, mbar, tensor_map, k0, row0, *, loc=None, ip=None):
    """K7-LAT pair: one {64, rows} box of A at (k0, row0) into this CTA's SMEM, L2 evict_first, completing its bytes on
    the pair LEADER's copy of `mbar` (cta_group::2: the peer bit of the barrier address cleared)."""
    code = "{ .reg .b64 pol; .reg .b32 mb; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
    code += "and.b32 mb, $4, 0xFEFFFFFF; "
    code += "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
    code += ".L2::cache_hint.cta_group::2 [$0], [$1, {$2, $3}], [mb], pol; }"
    operands = [smem.toint().ir_value(), tensor_map.ir_value(), k0.ir_value()]
    operands += [row0.ir_value(), mbar.toint().ir_value()]
    _asm(code, "r,l,r,r,r", operands, loc, ip)


@dsl_user_op
def _tma_load_nohint(smem, mbar, tensor_map, k0, row0, pair: bool, *, loc=None, ip=None):
    """SEG-A: one {64, rows} box of A at (k0, row0), no L2 cache hint (pair: completes on the leader's barrier)."""
    if pair:
        code = "{ .reg .b32 mb; and.b32 mb, $4, 0xFEFFFFFF; "
        code += "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::2"
        code += " [$0], [$1, {$2, $3}], [mb]; }"
    else:
        code = "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [$0], [$1, {$2, $3}], [$4];"
    operands = [smem.toint().ir_value(), tensor_map.ir_value(), k0.ir_value()]
    operands += [row0.ir_value(), mbar.toint().ir_value()]
    _asm(code, "r,l,r,r,r", operands, loc, ip)


@dsl_user_op
def _stamp(addr, *, loc=None, ip=None):
    """K7-LAT trace: st.global.u64 [addr] = %globaltimer."""
    _asm("{ .reg .b64 t; mov.u64 t, %globaltimer; st.global.u64 [$0], t; }", "l", [addr.ir_value()], loc, ip)


@dsl_user_op
def _wait_cluster(mbar, phase, *, loc=None, ip=None):
    """`cute.arch.mbarrier_wait` at `.acquire.cluster` (remote `st.async`)."""
    code = "{ .reg .pred P1; LAB_WAIT: "
    code += "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [$0], $1, "
    code += "10000000; @P1 bra.uni DONE; bra.uni LAB_WAIT; DONE: }"
    _asm(code, "r,r", [mbar.toint().ir_value(), phase.ir_value()], loc, ip)


@dsl_user_op
def _fence_tcgen05(*, before=False, loc=None, ip=None):
    side = "before" if before else "after"
    _asm(f"tcgen05.fence::{side}_thread_sync;", "", [], loc, ip)


@dsl_user_op
def _trap(*, loc=None, ip=None):
    _asm("trap;", "", [], loc, ip)


@dsl_user_op
def _arrive_remote(mbar, peer, *, relaxed=False, loc=None, ip=None):
    """K7 alias: one release (K7-LAT epifix 4: relaxed, after a fence.acq_rel.cluster) arrival (cluster scope) on CTA
    `peer`'s copy of the local mbarrier `mbar`."""
    sem = "relaxed" if relaxed else "release"
    code = "{ .reg .b32 ra; mapa.shared::cluster.u32 ra, $0, $1; "
    code += f"mbarrier.arrive.{sem}.cluster.shared::cluster.b64 _, [ra]; }}"
    _asm(code, "r,r", [mbar.toint().ir_value(), peer.ir_value()], loc, ip)


@dsl_user_op
def _fence_acq_rel_cluster(*, loc=None, ip=None):
    _asm("fence.acq_rel.cluster;", "", [], loc, ip)


@dsl_user_op
def _st_async_v4_at(v0, v1, v2, v3, addr, mbar, peer, *, loc=None, ip=None):
    """K7 alias: `st.async` of four FP32 to CTA `peer`'s SMEM byte address `addr` (Int32, local window), completing
    16 transaction bytes on `peer`'s copy of `mbar` (as FlashInfer's _store_shared_remote_v4)."""
    code = "{ .reg .b32 ra, rb; mapa.shared::cluster.u32 ra, $0, $6; mapa.shared::cluster.u32 rb, $5, $6; "
    code += "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [ra], {$1, $2, $3, $4}, [rb]; }"
    vals = [Float32(v).bitcast(Int32).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)]
    _asm(code, "r,r,r,r,r,r,r", [addr.ir_value(), *vals, mbar.toint().ir_value(), peer.ir_value()], loc, ip)


@dsl_user_op
def _ld_shared_v4(addr, *, loc=None, ip=None):
    """K7 alias: four FP32 from the local SMEM byte address `addr` (Int32)."""
    ty = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    v = llvm.inline_asm(ty, [addr.ir_value()], "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r",
                        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                        loc=loc, ip=ip)
    return tuple(Float32(llvm.extractvalue(Float32.mlir_type, v, [i], loc=loc, ip=ip)) for i in range(4))


def _smem(dtype, size, alignment, layout=None):
    layout = cute.make_layout(size) if layout is None else layout
    return cute_ext.allocate(dtype, cute.AddressSpace.smem, layout, alignment=alignment)


class K7SplitKGemm:
    """BF16 GEMM with a cluster-local, subtile-owner split-K reduction; `a_map` is the
    device address of A's tensor map (box {64, mma_m}, 128-byte swizzle)."""

    def __init__(self, *, tactic: K7Tactic):
        self.acc_dtype = cutlass.Float32
        self.cta_m, self.cta_n, self.cta_k = tactic.mma_m, tactic.mma_n, tactic.cta_k
        assert self.cta_k in (64, 128) and 8 <= self.cta_n <= 256 and self.cta_n % 8 == 0
        self.num_ab_stage, self.split_k = tactic.ab_stages, tactic.split_k
        self.wlanes = tactic.wlanes
        assert 1 <= self.wlanes <= 32
        self.threads_per_cta, self.epilog_threads = 256, 128
        self.pair = bool(tactic.pair)
        if self.pair:
            # K7-LAT: cluster (2, split, 1), ranks 2 s + v (v = pair index, s = split rank); one M 256 MMA per pair
            assert tactic.mma_m == 128 and tactic.mma_n % 32 == 0 and 2 * tactic.split_k <= 16, tactic
            self.mma_tiler_mn = (2 * tactic.mma_m, tactic.mma_n)
            self.cta_group = tcgen05.CtaGroup.TWO
            self.cluster_shape = (2, tactic.split_k, 1)
        else:
            self.mma_tiler_mn = (tactic.mma_m, tactic.mma_n)
            self.cta_group = tcgen05.CtaGroup.ONE
            self.cluster_shape = (1, tactic.split_k, 1)
        self.b_rows = tactic.b_rows
        self.epi_n, self.subtiles, self.owned = tactic.epi_n, tactic.subtiles, tactic.owned
        assert not tactic.residual, "K7 BF16: residual epilogue not implemented yet"
        self.vpt = tactic.mma_m * self.epi_n // self.epilog_threads  # values per thread per subtile
        assert self.vpt % 4 == 0, "remote stores move 4 values"
        self.vpp = self.epilog_threads * self.vpt  # values per peer per subtile
        self.mailbox_elements = max(4, tactic.mailbox_elements())
        self.subtile_bytes = (tactic.split_k - 1) * self.vpp * 4
        self.alias = bool(tactic.alias) and tactic.split_k > 1
        self.dyn_epi = bool(tactic.dyn_epi) and tactic.split_k > 1
        self.trace = bool(tactic.trace)
        self.epifix = int(tactic.epifix) if tactic.split_k > 1 else 0
        self.fx_flags = bool(self.epifix & 2) and self.alias
        self.whint = int(getattr(tactic, "whint", 0))
        self.tc = bool(getattr(tactic, "wtc", 0))
        self.sa_bytes = tactic.mma_m * tactic.cta_k * 2 * tactic.ab_stages
        if self.alias:
            ab = (tactic.mma_m + tactic.b_rows) * tactic.cta_k * 2 * tactic.ab_stages
            assert ab >= 4 * self.mailbox_elements, "K7 alias: the A / B stages must hold the mailbox"

    def cta_of(self, s, v):
        """Cluster rank of split rank `s` in this CTA's pair column `v` (pair=False: s)."""
        if self.pair:
            return s * Int32(2) + v
        return s

    def stamp(self, base, idx):
        """K7-LAT trace: stamp `idx` of this CTA (base = the CTA's 64-B slot address, Int64); trace off: no code."""
        if self.trace:
            _stamp(base + Int64(8 * idx))

    def ranks(self):
        """(split rank, pair index v, pair leader rank) of this CTA (trace-time helper)."""
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        if self.pair:
            v = rank % Int32(2)
            return rank // Int32(2), v, rank - v
        return rank, Int32(0), rank

    @cute.experimental.jit
    def __call__(
        self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, bias: cute.Tensor,
        a_map: cutlass.Int64, stream: _cuda.CUstream,
    ):  # fmt: skip
        # `bias` is the residual (same layout as c) when the tactic has one.
        # Grid-y packs output-N tile and cluster rank.
        self.kernel(a, b, c, bias, a_map).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(utils.get_smem_capacity_in_bytes("sm_100")),
            stream=stream,
            use_pdl=True,
        )

    @cute.experimental.kernel
    def kernel(
        self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mBias: cute.Tensor,
        a_map: cutlass.Int64,
    ):  # fmt: skip
        """A (M, K, L) and B (N, K, L) K-major, C (M, N, L) M-major; bias = residual (C layout) or unused."""
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        majors = (utils.LayoutEnum.from_tensor(t).mma_major_mode() for t in (mA, mB))
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype, ab_dtype, *majors, self.acc_dtype, self.cta_group,
            self.mma_tiler_mn,
        )  # fmt: skip

        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank, pair_v, leader = self.ranks()
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tslot = Int64(0)
        if cutlass.const_expr(self.trace):
            gdim = cute.arch.grid_dim()
            cta_lin = block_idx[0] + block_idx[1] * gdim[0]
            tslot = mBias.iterator.toint() + Int64(cta_lin) * Int64(64)
            if cute.arch.thread_idx()[0] == 0:
                self.stamp(tslot, 0)

        shape = (tiled_mma, mnk_tiler, ab_dtype, stages)
        sA = _smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_a(*shape))
        sB = _smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_b(*shape))
        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=1
        )
        bar_full = _smem(cutlass.Int64, stages, 8).iterator
        bar_empty = _smem(cutlass.Int64, stages, 8).iterator
        bar_tma_epilog = _smem(cutlass.Int64, 1, 8).iterator  # FlashInfer's bias
        bar_mma_epilog = _smem(cutlass.Int64, 1, 8).iterator
        bar_tmem_alloc = _smem(cutlass.Int64, 1, 8).iterator
        tmem_base_ptr = _smem(cutlass.Int32, 1, 4).iterator
        mailbox, bar_reduce, bar_free = sA, bar_mma_epilog, bar_mma_epilog  # split 1: compile-time dead
        if cutlass.const_expr(self.split_k > 1):
            if cutlass.const_expr(self.alias):
                # MOE-FRONT2 alias: the mailbox is the A / B stages (byte-addressed from sA's base, sB contiguous)
                # (K7-LAT epifix: one flag per split rank: bar_free + s = 'split rank s's stages are free')
                bar_free = _smem(cutlass.Int64, self.split_k if self.fx_flags else 1, 8).iterator
            else:
                mailbox = _smem(cutlass.Float32, self.mailbox_elements, 128)
            bar_reduce = _smem(cutlass.Int64, self.subtiles, 8).iterator

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    # pair: both CTAs' weight + activation producers arrive on the leader's copy
                    cute.arch.mbarrier_init(bar_full + i, 4 if self.pair else 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                if cutlass.const_expr(self.split_k > 1):
                    # Owner arrival plus peer transaction-byte credits, per subtile.
                    for j in range(self.subtiles):
                        cute.arch.mbarrier_init(bar_reduce + j, 1)
                    if cutlass.const_expr(self.alias):
                        if cutlass.const_expr(self.fx_flags):
                            for r in range(self.split_k):
                                cute.arch.mbarrier_init(bar_free + r, 1)  # split rank r's own arrival
                        else:
                            cute.arch.mbarrier_init(bar_free, self.split_k)  # one arrival per cluster CTA

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1 or self.pair):
            cute.arch.cluster_arrive_relaxed()  # peers' barriers before their stores
        else:
            cute.arch.barrier()

        # K tiles distributed floor/ceil over the cluster.
        k_tiles = cute.size(mA, mode=[1]) // self.cta_k
        k_tile_start = (split_rank * k_tiles) // self.split_k
        k_tile_count = ((split_rank + 1) * k_tiles) // self.split_k - k_tile_start

        if cutlass.const_expr(self.split_k > 1 or self.pair):
            cute.arch.cluster_wait()

        # Warp 3 is idle; warps 4-7 run the epilogue.
        tiles = (k_tile_start, k_tile_count)
        if warp_idx == 0:
            wrow0 = bidx * self.cta_m
            if cutlass.const_expr(self.tc):
                # STREAM-1 tc: block (row block, K64 tile) starts at W' row (row0 / 128 x K / 64 + k / 64) x 128
                wrow0 = wrow0 * (cute.size(mA, mode=[1]) // ATOM_K)
            self.weight_warp(bar_full, bar_empty, sA, a_map, wrow0, *tiles, leader, tslot)
        elif warp_idx == 1:
            b_tile = cute.local_tile(mB, (self.b_rows, self.cta_k), (n_idx * self.cluster_shape[0] + pair_v, None,
                                                                     l_idx))
            b_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")
            self.activation_warp(bar_full, bar_empty, b_tile, sB, b_map, *tiles, leader, tslot)
        elif warp_idx == 2:
            k_blocks = self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2])
            self.mma_warp(
                bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma, sA, sB,
                tmem_base_ptr, acc_layout, k_blocks, k_tile_count, pair_v, leader, tslot,
            )  # fmt: skip
        elif warp_idx >= 4:
            tile = cute.local_tile(mC, (self.cta_m, self.cta_n), (bidx, n_idx, l_idx))
            rtile = cute.local_tile(mBias, (self.cta_m, self.cta_n), (bidx, n_idx, l_idx))
            self.epilog_warp(
                bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout, tile, rtile,
                cute.arch.thread_idx()[0] - 128, mC.element_type,
                utils.LayoutEnum.from_tensor(mC), mailbox, bar_reduce, split_rank, sB, bar_free, pair_v, tslot,
            )  # fmt: skip

    def _arm(self, bar, nbytes, leader):
        """arrive.expect_tx on this CTA's (pair: the leader's) copy of `bar`."""
        if self.pair:
            cute.arch.mbarrier_arrive_and_expect_tx(bar, nbytes, peer_cta_rank_in_cluster=leader)
        else:
            cute.arch.mbarrier_arrive_and_expect_tx(bar, nbytes)

    def _weight_box(self, box, mbar, a_map, k, row0):
        if self.whint == 1:
            _tma_load_nohint(box, mbar, a_map, k, row0, self.pair)
        elif self.pair:
            _tma_load_evict_first_pair(box, mbar, a_map, k, row0)
        else:
            _tma_load_evict_first(box, mbar, a_map, k, row0)

    @cute.experimental.jit
    def weight_warp(
        self, bar_full, bar_empty, s_tile: cute.Tensor, a_map: cutlass.Int64,
        row0: cutlass.Int32, k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32,
        leader: cutlass.Int32 = 0, tslot: cutlass.Int64 = 0,
    ):  # fmt: skip
        """A: two evict_first boxes per K tile, before the PDL wait (weights)."""
        stages = self.num_ab_stage
        stage_bytes = cute.size_in_bytes(
            s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))
        )
        _acquire_tensor_map(a_map)
        empty_phase = cutlass.Int32(1)
        atoms = self.cta_k // ATOM_K
        lane = cute.arch.lane_idx()
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if cutlass.const_expr(self.wlanes == 1):
                with cute.arch.elect_one():
                    self._arm(bar_full + stage, stage_bytes, leader)
                with cute.arch.elect_one():
                    k0 = (k_tile_start + k_tile) * self.cta_k
                    tile = s_tile[None, None, None, stage].iterator
                    for atom in cutlass.range_constexpr(atoms):
                        box, mbar = tile + atom * self.cta_m * ATOM_K, bar_full + stage
                        k = k0 + atom * ATOM_K
                        if cutlass.const_expr(self.tc):
                            self._weight_box(box, mbar, a_map, cutlass.Int32(0), row0 + k * 2)
                        else:
                            self._weight_box(box, mbar, a_map, k, row0)
            else:
                # K7-ML: box (k_tile, atom) from lane (k_tile * atoms + atom) % wlanes; atom 0's lane arms the barrier
                first = (k_tile * atoms) % self.wlanes
                if lane == first:
                    self._arm(bar_full + stage, stage_bytes, leader)
                cute.arch.sync_warp()
                k0 = (k_tile_start + k_tile) * self.cta_k
                tile = s_tile[None, None, None, stage].iterator
                for atom in cutlass.range_constexpr(atoms):
                    if lane == (k_tile * atoms + atom) % self.wlanes:
                        box, mbar = tile + atom * self.cta_m * ATOM_K, bar_full + stage
                        k = k0 + atom * ATOM_K
                        if cutlass.const_expr(self.tc):
                            self._weight_box(box, mbar, a_map, cutlass.Int32(0), row0 + k * 2)
                        else:
                            self._weight_box(box, mbar, a_map, k, row0)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

        if cutlass.const_expr(self.trace):
            if lane == 0:
                self.stamp(tslot, 1)
        if cutlass.const_expr(getattr(self, "pdl_trigger", True)):
            # (DEP-FRONT FR3: pdl_trigger False = no early trigger; the dependent grid launches at this grid's end)
            cute.arch.griddepcontrol_launch_dependents()
        self.drain(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def activation_warp(
        self, bar_full, bar_empty, g_tile: cute.Tensor, s_tile: cute.Tensor,
        cta_v_map: cute.Layout, k_tile_start: cutlass.Int32,
        k_tile_count: cutlass.Int32, leader: cutlass.Int32 = 0, tslot: cutlass.Int64 = 0,
    ):  # fmt: skip
        """B (the activations): after the PDL wait."""
        stages = self.num_ab_stage
        stage_bytes = cute.size_in_bytes(
            s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))
        )
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.trace):
            if cute.arch.lane_idx() == 0:
                self.stamp(tslot, 7)
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                self._arm(bar_full + stage, stage_bytes, leader)
            # pair: SM100_TMA_LOAD_2SM completes this CTA's half on the leader's barrier
            op = cute_ext.OperationTypeEnum.SM100_TMA_LOAD_2SM if self.pair else cute_ext.OperationTypeEnum.SM90_TMA_LOAD
            cute_ext.tma_load(
                g_tile[None, None, k_tile_start + k_tile],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=op,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        self.drain(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def drain(self, bar_empty, empty_phase: cutlass.Int32, k_tile_count: cutlass.Int32):
        stages = self.num_ab_stage
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self, bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc,
        tiled_mma: cute.TiledMma, sA: cute.Tensor, sB: cute.Tensor, tmem_base_ptr,
        acc_layout: cutlass.Constexpr, mma_inst_tile_k: cutlass.Constexpr,
        k_tile_count: cutlass.Int32, pair_v: cutlass.Int32 = 0, leader: cutlass.Int32 = 0,
        tslot: cutlass.Int64 = 0,
    ):  # fmt: skip
        num_tmem_cols = 256
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=self.pair)
        _fence_tcgen05(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=self.pair)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        # pair: only the leader issues the M 256 MMAs; its commits arrive in both CTAs of the pair (ranks leader,
        # leader + 1) at the same barrier offsets
        cmask = None
        if cutlass.const_expr(self.pair):
            cmask = Int32(3) << leader
        if pair_v == 0:
            mma_atom = cute.make_mma_atom(tiled_mma.op)
            full_phase = cutlass.Int32(0)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.num_ab_stage
                cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                _fence_tcgen05()
                if cutlass.const_expr(self.trace):
                    if cute.arch.lane_idx() == 0:
                        if k_tile == 0:
                            self.stamp(tslot, 2)
                        if k_tile == k_tile_count - 1:
                            self.stamp(tslot, 3)
                for k_block in range(mma_inst_tile_k):
                    accumulate = k_tile != 0 if k_block == 0 else True
                    mma_atom.set(tcgen05.Field.ACCUMULATE, accumulate)
                    cute_ext.dot(
                        mma_atom,
                        cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                        cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                        accumulator,
                    )
                with cute.arch.elect_one():
                    tcgen05.commit(bar_empty + stage, cmask, self.cta_group)
                if stage == self.num_ab_stage - 1:
                    full_phase = full_phase ^ 1

            with cute.arch.elect_one():
                tcgen05.commit(bar_mma_epilog, cmask, self.cta_group)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)  # the release lands in phase 1
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        _fence_tcgen05()
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=self.pair)

    @cute.experimental.jit
    def send_partial(self, rAcc, mailbox, mbase: cutlass.Int32, base, peer, epi_tid: cutlass.Int32, mbar, owner):
        """Peer: this subtile's FP32 partial -> the owner's mailbox slot `peer` (thread-interleaved 16 B chunks)."""
        vpt, vpp = self.vpt, self.vpp
        for i in cutlass.range_constexpr(0, vpt, 4):
            words = (rAcc[i], rAcc[i + 1], rAcc[i + 2], rAcc[i + 3])
            if cutlass.const_expr(self.alias):
                off = base + peer * vpp + (i // 4) * (4 * self.epilog_threads) + epi_tid * 4
                _st_async_v4_at(*words, mbase + off * Int32(4), mbar, owner)
            else:
                slot = mailbox.iterator + base + peer * vpp + (i // 4) * (4 * self.epilog_threads)
                slot = slot + epi_tid * 4
                _store_shared_remote_v4(*words, slot, mbar, owner)

    @cute.experimental.jit
    def owner_reduce(self, rAcc, mailbox, mbase: cutlass.Int32, base, epi_tid: cutlass.Int32, mbar):
        """Owner: wait for the peers' partials of this subtile, add them in peer order."""
        vpt, vpp = self.vpt, self.vpp
        if epi_tid == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(mbar, self.subtile_bytes)
        _wait_cluster(mbar, Int32(0))
        if cutlass.const_expr(self.alias):
            self.reduce_owned(rAcc, mbase, base, epi_tid)
        else:
            for p in cutlass.range_constexpr(self.split_k - 1):
                for i in cutlass.range_constexpr(vpt):
                    chunk = base + p * vpp + (i // 4) * (4 * self.epilog_threads) + i % 4
                    rAcc[i] = rAcc[i] + mailbox[chunk + epi_tid * 4]

    @cute.experimental.jit
    def epi_dyn(self, thr_t2r, acc_epi, rAcc, rD, gD_epi, c_dtype: cutlass.Constexpr, mailbox, mbase: cutlass.Int32,
                bar_reduce, bar_tmem_alloc, split_rank: cutlass.Int32, rot: cutlass.Int32, epi_tid: cutlass.Int32,
                pair_v: cutlass.Int32 = 0, bar_free=None):
        """K7 dyn_epi (split > 1): the subtile loop at run time, same visiting order as the unrolled loop."""
        blk, nsub = self.owned, self.subtiles
        for jj in cutlass.range(nsub, unroll=1):
            j = (jj + rot) % nsub
            cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, j], rAcc)
            if jj == nsub - 1:
                cute.arch.fence_view_async_tmem_load()
                _fence_tcgen05(before=True)
                cute.arch.mbarrier_arrive(bar_tmem_alloc)
            owner = j // blk
            base = (j - owner * blk) * (self.split_k - 1) * self.vpp
            if split_rank != owner:
                peer = split_rank
                if split_rank > owner:
                    peer = split_rank - Int32(1)
                self.free_wait(bar_free, owner)
                self.send_partial(rAcc, mailbox, mbase, base, peer, epi_tid, bar_reduce + j,
                                  self.cta_of(owner, pair_v))
            else:
                self.owner_reduce(rAcc, mailbox, mbase, base, epi_tid, bar_reduce + j)
                rD.store(rAcc.load().to(c_dtype))
                cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, j])

    @cute.experimental.jit
    def alias_free(self, epi_tid: cutlass.Int32, mailbox, sB, bar_free, pair_v: cutlass.Int32 = 0,
                   split_rank: cutlass.Int32 = 0):
        """K7 alias (after this CTA's MMAs completed): tell every cluster CTA that this CTA's stages are free, then
        wait until every CTA's are; returns the mailbox byte address (sA's base). alias=False: 0, no-op."""
        mbase = Int32(0)
        if cutlass.const_expr(self.alias):
            mbase = mailbox.iterator.toint()
            if epi_tid == 0:
                if sB.iterator.toint() != mbase + Int32(self.sa_bytes):
                    _trap()  # sB must follow sA (the mailbox spans both)
                if cutlass.const_expr(self.epifix & 4):
                    _fence_acq_rel_cluster()
                for r in cutlass.range_constexpr(self.split_k):
                    if cutlass.const_expr(self.fx_flags):
                        _arrive_remote(bar_free + split_rank, self.cta_of(Int32(r), pair_v),
                                       relaxed=bool(self.epifix & 4))
                    else:
                        _arrive_remote(bar_free, self.cta_of(Int32(r), pair_v), relaxed=bool(self.epifix & 4))
            if cutlass.const_expr(not self.fx_flags):
                _wait_cluster(bar_free, Int32(0))
        return mbase

    def free_wait(self, bar_free, owner):
        """K7-LAT epifix + alias: before storing into `owner`'s mailbox, wait for that owner's 'stages free' flag."""
        if self.fx_flags:
            _wait_cluster(bar_free + owner, Int32(0))

    def rotation(self, split_rank):
        """Subtile visit start: the end of this rank's owned block (epifix: clamped to nsub, so a truncated or empty
        block is still visited last)."""
        blk, nsub = self.owned, self.subtiles
        e = (split_rank + Int32(1)) * blk
        if self.epifix & 1:
            e = cutlass.min(e, Int32(nsub))
        return e % nsub

    @cute.experimental.jit
    def reduce_owned(self, rAcc, mbase: cutlass.Int32, base, epi_tid: cutlass.Int32):
        """K7 alias owner: rAcc += the peers' partials of this subtile in peer order (16 B loads; the same adds in the
        same order as the alias=False loop)."""
        vpt, vpp = self.vpt, self.vpp
        for p in cutlass.range_constexpr(self.split_k - 1):
            for i in cutlass.range_constexpr(0, vpt, 4):
                off = base + p * vpp + (i // 4) * (4 * self.epilog_threads) + epi_tid * 4
                f0, f1, f2, f3 = _ld_shared_v4(mbase + off * Int32(4))
                rAcc[i] = rAcc[i] + f0
                rAcc[i + 1] = rAcc[i + 1] + f1
                rAcc[i + 2] = rAcc[i + 2] + f2
                rAcc[i + 3] = rAcc[i + 3] + f3

    @cute.experimental.jit
    def epilog_warp(
        self, bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr,
        acc_layout: cutlass.Constexpr, gD_tile: cute.Tensor, gR_tile: cute.Tensor,
        epi_tid: cutlass.Int32, c_dtype: cutlass.Constexpr, d_layout: cutlass.Constexpr,
        mailbox, bar_reduce, split_rank: cutlass.Int32, sB=None, bar_free=None, pair_v: cutlass.Int32 = 0,
        tslot: cutlass.Int64 = 0,
    ):  # fmt: skip
        # Wait until MMA publishes the TMEM base pointer.
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _fence_tcgen05()
        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.epi_n)
        load_op = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k), d_layout, c_dtype, self.acc_dtype,
            epi_tile, False,
        )  # fmt: skip
        acc_epi = cute.flat_divide(acc_view, epi_tile)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(load_op, acc_epi[None, None, 0, 0])
        gD_epi = cute.flat_divide(gD_tile, epi_tile)

        # Match each epilogue thread's TMEM partition in RMEM.
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rmem = cute.AddressSpace.rmem
        rAcc = cute_ext.allocate(self.acc_dtype, rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(c_dtype, rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        _fence_tcgen05()
        if cutlass.const_expr(self.trace):
            if epi_tid == 0:
                self.stamp(tslot, 4)
        mbase = self.alias_free(epi_tid, mailbox, sB, bar_free, pair_v, split_rank)
        if cutlass.const_expr(self.trace):
            if epi_tid == 0:
                self.stamp(tslot, 5)
        # Subtile j's owner CTA (j % split) sums the peers' FP32 partials in rank order
        # and stores it; mailbox slot (j // split) of the owner holds the peers' copies.
        vpt, vpp = self.vpt, self.vpp
        blk, nsub = self.owned, self.subtiles
        # Blocked ownership (rank r owns subtiles [r*blk, (r+1)*blk)); each rank visits its own block last, so
        # every rank sends all of its partials before waiting on any (no wait chains through peers' stores).
        rot = self.rotation(split_rank)
        if cutlass.const_expr(self.dyn_epi):
            self.epi_dyn(thr_t2r, acc_epi, rAcc, rD, gD_epi, c_dtype, mailbox, mbase, bar_reduce, bar_tmem_alloc,
                         split_rank, rot, epi_tid, pair_v, bar_free)
        for jj in cutlass.range_constexpr(0 if self.dyn_epi else nsub):
            j = jj
            if cutlass.const_expr(self.split_k > 1):
                j = (Int32(jj) + rot) % nsub
            cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, j], rAcc)
            if cutlass.const_expr(jj == nsub - 1):
                # Make tcgen05.ld visible before TMEM release and RMEM use.
                cute.arch.fence_view_async_tmem_load()
                _fence_tcgen05(before=True)
                cute.arch.mbarrier_arrive(bar_tmem_alloc)
            if cutlass.const_expr(self.split_k > 1):
                owner = j // blk
                base = (j - owner * blk) * (self.split_k - 1) * vpp
                if split_rank != owner:
                    peer = split_rank
                    if split_rank > owner:
                        peer = split_rank - Int32(1)
                    dst = self.cta_of(owner, pair_v)
                    self.free_wait(bar_free, owner)
                    for i in cutlass.range_constexpr(0, vpt, 4):
                        words = (rAcc[i], rAcc[i + 1], rAcc[i + 2], rAcc[i + 3])
                        # thread-interleaved 16 B chunks: conflict-free smem banks
                        if cutlass.const_expr(self.alias):
                            off = base + peer * vpp + (i // 4) * (4 * self.epilog_threads) + epi_tid * 4
                            _st_async_v4_at(*words, mbase + off * Int32(4), bar_reduce + j, dst)
                        else:
                            slot = mailbox.iterator + base + peer * vpp + (i // 4) * (4 * self.epilog_threads)
                            slot = slot + epi_tid * 4
                            _store_shared_remote_v4(*words, slot, bar_reduce + j, dst)
                else:
                    if epi_tid == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce + j, self.subtile_bytes)
                    _wait_cluster(bar_reduce + j, Int32(0))
                    if cutlass.const_expr(self.alias):
                        self.reduce_owned(rAcc, mbase, base, epi_tid)
                    else:
                        for p in cutlass.range_constexpr(self.split_k - 1):
                            for i in cutlass.range_constexpr(vpt):
                                chunk = base + p * vpp + (i // 4) * (4 * self.epilog_threads) + i % 4
                                rAcc[i] = rAcc[i] + mailbox[chunk + epi_tid * 4]
                    rD.store(rAcc.load().to(c_dtype))
                    cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, j])
            else:
                rD.store(rAcc.load().to(c_dtype))
                # Preserve TMEM coordinates; the copy predicates output tails.
                cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, j])
        if cutlass.const_expr(self.trace):
            if epi_tid == 0:
                self.stamp(tslot, 6)
