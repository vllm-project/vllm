# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PFCP exchange kernels (pf-cp-xk): drop-in replacements for the per-layer
exchanges of the PFCP prototype (ops/pf_cp.py) with the step's metadata built
once on the host and uploaded once per step (no H2D / host sync per layer, no
Python per-slice copy loops).

Per CP step the model runner builds one ``XkStep`` from the step plan (identical
on every DP rank). Per layer:
  * ``conv_halo_xk``  (KDA, before the conv): one gather kernel packs the local
    slices' pre-conv tails (and the owner's conv state for slice 0), one
    all_to_all_single, one scatter kernel writes each local slice's halo into its
    conv-state slot. Replaces pf_cp.conv_halo_a2a + the per-work slot writes.
  * ``kda_cp_scan``   (KDA, after the conv): K1 + transition passes for helper
    slices (same launches as the prototype), one pack kernel (M, C head shards +
    the owner's X0 shard straight from its state slot), a2a #1, the head-sharded
    fp32 chain scan reading the receive buffer through device offset tables and
    writing X_p straight into the a2a #2 send layout, a2a #2, one scatter kernel
    writing X_p into each local slice's state slot. Replaces
    pf_cp.kda_cp_layer(run_output=False) + the per-work state writes.
    Arithmetic: the scan kernel is the body of kda_segscan._chain_scan_kernel
    (same fp32 ieee dot order, bf16 rounding of X0) with indirect addressing, so
    X_p is bitwise the prototype's (checked by a microbenchmark).
  * ``dsa_gather_xk`` (DSA): row-block gather kernel + all_gather + index_select
    (replaces the per-slice torch.cat loop of pf_cp.dsa_gather_insert).
  * ``CtxShipper``     (step start, all DSA layers): the owner's context KV
    [0, ctx) is broadcast (NCCL ring/NVLS) per layer on a side stream with a
    dedicated communicator, one CUDA event per layer; a DSA layer waits only for
    its own layer's event, so shipping overlaps the preceding layers. Replaces the
    owner p2p all_to_all of PfcpRunner.copy_context (the owner sent k-1 copies).
All functions are called by every rank of the DP group in the same order (ranks
without local slices take part with empty sends).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from vllm import env_reads
from vllm.models.kimi_k3.nvidia.ops import kda_segscan
from vllm.v1.core.sched.pf_cp_plan import head_shards

_D = 128
_DD = _D * _D
_NF = 8  # int64 fields per copy-table entry
_BLOCK = 4096


# --- kernels -------------------------------------------------------------------


@triton.jit
def _rowcopy_kernel(
    src_ptr,
    dst_ptr,
    tab_ptr,  # [E, 8] int64: src_off, src_rs, dst_off, dst_rs, nrows, rowlen, src_slot_i, dst_slot_i
    sslot_ptr,  # int slot table (src indirection), -1 = zeros
    dslot_ptr,  # int slot table (dst indirection)
    src_sstride,
    dst_sstride,
    BLOCK: tl.constexpr,
    SRC_SLOT: tl.constexpr,
    DST_SLOT: tl.constexpr,
    PEER: tl.constexpr = False,  # dst = peer region: field 7 = peer rank, dslot_ptr = peer base addresses
    region_off=0,  # PEER: byte offset of the region inside every peer's symmetric buffer
    src_cs=1,  # column (element) stride of src / dst rows (PFCP6: conv-state layouts whose channel dim is strided)
    dst_cs=1,
):
    e = tl.program_id(0)
    c = tl.program_id(1)
    t = tab_ptr + e * 8
    src_off = tl.load(t + 0)
    srs = tl.load(t + 1)
    dst_off = tl.load(t + 2)
    drs = tl.load(t + 3)
    nrows = tl.load(t + 4)
    rowlen = tl.load(t + 5)
    n = nrows * rowlen
    idx = c.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = idx < n
    r = idx // rowlen
    col = idx - r * rowlen
    lm = m
    if SRC_SLOT:
        slot = tl.load(sslot_ptr + tl.load(t + 6)).to(tl.int64)
        lm = m & (slot >= 0)
        src_off += tl.maximum(slot, 0) * src_sstride
    x = tl.load(src_ptr + src_off + r * srs + col * src_cs, mask=lm, other=0.0)
    if PEER:
        base = (tl.load(dslot_ptr + tl.load(t + 7)) + region_off).to(
            tl.pointer_type(dst_ptr.dtype.element_ty)
        )
        tl.store(base + dst_off + r * drs + col * dst_cs, x.to(dst_ptr.dtype.element_ty), mask=m)
    else:
        if DST_SLOT:
            dslot = tl.load(dslot_ptr + tl.load(t + 7)).to(tl.int64)
            dst_off += dslot * dst_sstride
        tl.store(dst_ptr + dst_off + r * drs + col * dst_cs, x.to(dst_ptr.dtype.element_ty), mask=m)


@triton.jit
def _xk_scan_kernel(
    recv_ptr,  # fp32 a2a #1 receive buffer: [2, hs, D, D] (M, C) blocks + [hs, D, D] X0 blocks
    x_ptr,  # fp32 a2a #2 send buffer: [hs, D, D] X_p blocks
    moff_ptr,  # [S, MAXC] int64 offset of slice p's (M, C) block in recv
    xoff_ptr,  # [S, MAXC] int64 offset of slice p's X block in x
    ioff_ptr,  # [S] int64 offset of the request's X0 block in recv
    cnt_ptr,  # [S] int32 slices per request
    HS_DD,  # hs * D * D (C follows M inside a block)
    MAXC: tl.constexpr,
    D: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
):
    # kda_segscan._chain_scan_kernel with indirect block addressing: one program
    # per (head, BV rows, request); x_{p+1} = x_p @ M_p + C_p, fp32 ieee, the same
    # load / dot / store sequence (bitwise the same partials).
    h = tl.program_id(0)
    rv = tl.program_id(1) * BV + tl.arange(0, BV)
    s = tl.program_id(2)
    cnt = tl.load(cnt_ptr + s)
    rn = tl.arange(0, D)
    hoff = h.to(tl.int64) * D * D
    row = hoff + rv[:, None] * D
    ioff = tl.load(ioff_ptr + s)
    x0 = tl.load(recv_ptr + ioff + row + rn[None, :])
    x0 = x0.to(tl.bfloat16).to(tl.float32)
    tl.store(x_ptr + tl.load(xoff_ptr + s * MAXC) + row + rn[None, :], x0)
    for j in range(cnt - 1):
        tl.debug_barrier()
        mo = tl.load(moff_ptr + s * MAXC + j)
        xj = tl.load(xoff_ptr + s * MAXC + j)
        xn = tl.load(xoff_ptr + s * MAXC + j + 1)
        acc = tl.load(recv_ptr + mo + HS_DD + row + rn[None, :])
        mb = recv_ptr + mo + hoff
        for kb in range(0, D, BK):
            rk = kb + tl.arange(0, BK)
            xa = tl.load(x_ptr + xj + row + rk[None, :])
            mm = tl.load(mb + rk[:, None] * D + rn[None, :])
            acc += tl.dot(xa, mm, input_precision="ieee")
        tl.store(x_ptr + xn + row + rn[None, :], acc)


@triton.jit
def _xk_scan_reg_kernel(
    recv_ptr,
    x_ptr,
    moff_ptr,
    xoff_ptr,
    ioff_ptr,
    cnt_ptr,
    HS_DD,
    MAXC: tl.constexpr,
    D: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
):
    # Register-resident variant: x_p stays in registers (no store -> barrier ->
    # reload round trip per step); one K = D dot per step seeded with C_p. Equal to
    # the reference only if Triton's ieee fp32 dot accumulates k in order into the
    # seed (checked bitwise by the bench before use; selected by PFXK_SCAN=reg).
    h = tl.program_id(0)
    rv = tl.program_id(1) * BV + tl.arange(0, BV)
    s = tl.program_id(2)
    cnt = tl.load(cnt_ptr + s)
    rn = tl.arange(0, D)
    hoff = h.to(tl.int64) * D * D
    row = hoff + rv[:, None] * D
    ioff = tl.load(ioff_ptr + s)
    x = tl.load(recv_ptr + ioff + row + rn[None, :])
    x = x.to(tl.bfloat16).to(tl.float32)
    tl.store(x_ptr + tl.load(xoff_ptr + s * MAXC) + row + rn[None, :], x)
    for j in range(cnt - 1):
        mo = tl.load(moff_ptr + s * MAXC + j)
        xn = tl.load(xoff_ptr + s * MAXC + j + 1)
        acc = tl.load(recv_ptr + mo + HS_DD + row + rn[None, :])
        mm = tl.load(recv_ptr + mo + hoff + rn[:, None] * D + rn[None, :])
        x = tl.dot(x, mm, acc, input_precision="ieee")
        tl.store(x_ptr + xn + row + rn[None, :], x)


@triton.jit
def _xk_scan_put_kernel(
    recv_ptr,  # local symmetric region: (M, C) + X0 blocks (a2a #1 layout)
    x_ptr,  # local fp32 scratch: X_p chain (send2 layout)
    moff_ptr,
    xoff_ptr,
    ioff_ptr,
    cnt_ptr,
    dpeer_ptr,  # [S, MAXC] int64 rank of slice p
    doff_ptr,  # [S, MAXC] int64 element offset of my X_p shard in that rank's region
    peer_ptr,  # [W] int64 peer base addresses
    region_off,
    HS_DD,
    MAXC: tl.constexpr,
    D: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
):
    # _xk_scan_kernel (same arithmetic) plus a store of each X_p straight into
    # the a2a #2 receive region of the slice's rank (NVLink, symmetric memory).
    h = tl.program_id(0)
    rv = tl.program_id(1) * BV + tl.arange(0, BV)
    s = tl.program_id(2)
    cnt = tl.load(cnt_ptr + s)
    rn = tl.arange(0, D)
    hoff = h.to(tl.int64) * D * D
    row = hoff + rv[:, None] * D
    ioff = tl.load(ioff_ptr + s)
    x0 = tl.load(recv_ptr + ioff + row + rn[None, :])
    x0 = x0.to(tl.bfloat16).to(tl.float32)
    tl.store(x_ptr + tl.load(xoff_ptr + s * MAXC) + row + rn[None, :], x0)
    pb = (tl.load(peer_ptr + tl.load(dpeer_ptr + s * MAXC)) + region_off).to(tl.pointer_type(tl.float32))
    tl.store(pb + tl.load(doff_ptr + s * MAXC) + row + rn[None, :], x0)
    for j in range(cnt - 1):
        tl.debug_barrier()
        mo = tl.load(moff_ptr + s * MAXC + j)
        xj = tl.load(xoff_ptr + s * MAXC + j)
        xn = tl.load(xoff_ptr + s * MAXC + j + 1)
        acc = tl.load(recv_ptr + mo + HS_DD + row + rn[None, :])
        mb = recv_ptr + mo + hoff
        for kb in range(0, D, BK):
            rk = kb + tl.arange(0, BK)
            xa = tl.load(x_ptr + xj + row + rk[None, :])
            mm = tl.load(mb + rk[:, None] * D + rn[None, :])
            acc += tl.dot(xa, mm, input_precision="ieee")
        tl.store(x_ptr + xn + row + rn[None, :], acc)
        pb = (tl.load(peer_ptr + tl.load(dpeer_ptr + s * MAXC + j + 1)) + region_off).to(
            tl.pointer_type(tl.float32)
        )
        tl.store(pb + tl.load(doff_ptr + s * MAXC + j + 1) + row + rn[None, :], acc)


@triton.jit
def _xk_scan_fma_kernel(
    recv_ptr,
    x_ptr,
    moff_ptr,
    xoff_ptr,
    ioff_ptr,
    cnt_ptr,
    dpeer_ptr,
    doff_ptr,
    peer_ptr,
    region_off,
    HS_DD,
    MAXC: tl.constexpr,
    D: tl.constexpr,
    BV: tl.constexpr,
    KU: tl.constexpr,
    PUT: tl.constexpr,
):
    # Same chain as _xk_scan_kernel with the [BV, D] x [D, D] product written as
    # explicit fused multiply-adds over k = 0 .. D-1 in order, seeded with C_p:
    # the order Triton's ieee fp32 dot uses (checked bitwise against v1 by the
    # bench), without the dot-operand layout conversions, and with BV = 4 / 8 rows
    # per program (4-8x more programs than the BV = 16 dot: the scan of one head
    # shard is latency-bound on few SMs). PUT: also store X_p into the slice
    # rank's symmetric region (as _xk_scan_put_kernel).
    h = tl.program_id(0)
    rv = tl.program_id(1) * BV + tl.arange(0, BV)
    s = tl.program_id(2)
    cnt = tl.load(cnt_ptr + s)
    rn = tl.arange(0, D)
    hoff = h.to(tl.int64) * D * D
    row = hoff + rv[:, None] * D
    ioff = tl.load(ioff_ptr + s)
    x0 = tl.load(recv_ptr + ioff + row + rn[None, :])
    x0 = x0.to(tl.bfloat16).to(tl.float32)
    tl.store(x_ptr + tl.load(xoff_ptr + s * MAXC) + row + rn[None, :], x0)
    if PUT:
        pb = (tl.load(peer_ptr + tl.load(dpeer_ptr + s * MAXC)) + region_off).to(tl.pointer_type(tl.float32))
        tl.store(pb + tl.load(doff_ptr + s * MAXC) + row + rn[None, :], x0)
    # offsets of step j are loaded during step j - 1 (off the dependent chain)
    mo = tl.load(moff_ptr + s * MAXC)
    xj = tl.load(xoff_ptr + s * MAXC)
    xn = tl.load(xoff_ptr + s * MAXC + 1)
    for j in range(cnt - 1):
        tl.debug_barrier()
        mo_n = tl.load(moff_ptr + s * MAXC + j + 1)
        xn_n = tl.load(xoff_ptr + s * MAXC + j + 2)
        acc = tl.load(recv_ptr + mo + HS_DD + row + rn[None, :])
        mb = recv_ptr + mo + hoff
        xr = x_ptr + xj + hoff + rv * D
        for kb in range(0, D, KU):
            for kk in tl.static_range(KU):
                xk = tl.load(xr + kb + kk)
                mk = tl.load(mb + (kb + kk) * D + rn)
                acc = tl.fma(xk[:, None], mk[None, :], acc)
        tl.store(x_ptr + xn + row + rn[None, :], acc)
        if PUT:
            pb = (tl.load(peer_ptr + tl.load(dpeer_ptr + s * MAXC + j + 1)) + region_off).to(
                tl.pointer_type(tl.float32)
            )
            tl.store(pb + tl.load(doff_ptr + s * MAXC + j + 1) + row + rn[None, :], acc)
        mo = mo_n
        xj = xn
        xn = xn_n


_SCAN_MODE = os.environ.get("PFXK_SCAN", "v1w8")  # v1 | v1w8 | reg (all bitwise-checked)
_TRANS: list = [None, None]


def _trans_dual() -> bool:
    """PFXK_TRANS == "dual", re-read only after os.environ was written (one KDA
    layer call each: a watched env read per call cost ~2.8 us x 69 layers)."""
    generation = env_reads.generation()
    if _TRANS[0] != generation:
        _TRANS[1] = os.environ.get("PFXK_TRANS", "dual") == "dual"
        _TRANS[0] = generation
    return _TRANS[1]


# PFXK_TRANS (read per call): "dual" = K1 + one K2 grid for M_p and C_p (PFCP7),
# "split" = K1, C pass, M pass (three launches). Bitwise identical.


def _rowcopy(src, dst, tab, nent, maxn, sslot=None, dslot=None, sss=0, dss=0, peers=None, region_off=0, scs=1, dcs=1):
    if nent == 0:
        return
    _rowcopy_kernel[(nent, triton.cdiv(maxn, _BLOCK))](
        src,
        dst,
        tab,
        sslot if sslot is not None else tab,
        peers if peers is not None else (dslot if dslot is not None else tab),
        sss,
        dss,
        BLOCK=_BLOCK,
        SRC_SLOT=sslot is not None,
        DST_SLOT=dslot is not None,
        PEER=peers is not None,
        region_off=region_off,
        src_cs=scs,
        dst_cs=dcs,
        num_warps=4,
    )


class XkSymm:
    """Symmetric-memory regions for one-shot NVLink exchanges (alternative to
    the NCCL all_to_alls): senders store straight into the receiver's region,
    then one ``handle.barrier()``; regions are double-buffered per exchange kind
    so one barrier per exchange suffices (a peer has finished reading a region
    before the barrier that precedes its next write). Collective construction
    on every rank of ``group``; capacities in elements per region."""

    KINDS = ("halo", "r1", "r2")

    def __init__(self, group, device, cap_halo: int, cap1: int, cap2: int):
        import torch.distributed._symmetric_memory as symm_mem

        self.dev = torch.device(device)
        sizes = {"halo": 2 * cap_halo, "r1": 4 * cap1, "r2": 4 * cap2}  # bytes (bf16 / fp32)
        self.caps = {"halo": cap_halo, "r1": cap1, "r2": cap2}
        self.off: dict[tuple[str, int], int] = {}
        o = 0
        for k in self.KINDS:
            for par in (0, 1):
                self.off[(k, par)] = o
                o += -(-sizes[k] // 256) * 256
        self.storage = symm_mem.empty(o, dtype=torch.uint8, device=self.dev)
        gname = group.group_name if group is not None else dist.group.WORLD.group_name
        self.handle = symm_mem.rendezvous(self.storage, gname)
        W = dist.get_world_size(group)
        self.peers = torch.tensor(
            [self.handle.get_buffer(p, [o], torch.uint8, 0).data_ptr() for p in range(W)],
            dtype=torch.int64,
            device=self.dev,
        )
        self.parity = {k: 0 for k in self.KINDS}
        self.handle.barrier()

    def next(self, kind: str) -> tuple[int, int]:
        par = self.parity[kind]
        self.parity[kind] ^= 1
        return par, self.off[(kind, par)]

    def local(self, kind: str, par: int, dtype: torch.dtype, numel: int) -> torch.Tensor:
        o = self.off[(kind, par)]
        es = torch.empty(0, dtype=dtype).element_size()
        return self.storage[o : o + numel * es].view(dtype)

    def barrier(self) -> None:
        self.handle.barrier()


# --- the step ------------------------------------------------------------------


@dataclass
class _Tab:
    off: int  # row offset into the step's int64 table tensor
    n: int  # entries
    maxn: int  # max elements per entry


class XkStep:
    """Per-step exchange metadata (built once on the host from the step plan,
    uploaded in one non-blocking H2D) and the step's fp32 exchange buffers.

    ``plan``: pf_cp_plan.CpStepPlan (identical on every rank). Local works are
    this rank's slices of multi-slice requests in plan order: ``self.works`` =
    [(req index, slice index)], the order every per-work argument follows.
    ``rows``: optional [(lo, hi)] batch rows of each local work (needed by
    conv_halo_xk / dsa_gather_xk). ``x0_slots``: owner only, per owned multi
    request in plan order (``self.owned``) the state slot holding the request's
    state at ctx (-1 = zeros, ctx 0); the same slot index addresses the conv
    state (halo0) and the recurrent state (X0).
    """

    def __init__(
        self,
        plan,
        heads: int,
        device,
        rows: list[tuple[int, int]] | None = None,
        x0_slots: list[int] | None = None,
        conv_width: int = 3,
    ):
        self.plan = plan
        self.rank, self.world = plan.rank, plan.world
        self.H = heads
        self.dev = torch.device(device)
        self.width = conv_width
        me, W, H = plan.rank, plan.world, heads
        reqs = plan.reqs
        self.mreqs = [ri for ri, r in enumerate(reqs) if r.multi]
        self.works = [
            (ri, p) for ri in self.mreqs for p, s in enumerate(reqs[ri].slices) if s.rank == me
        ]
        self.lw = {key: i for i, key in enumerate(self.works)}
        self.owned = [ri for ri in self.mreqs if reqs[ri].owner == me]
        self.rows = rows
        self.active = bool(self.mreqs)
        shards = head_shards(H, W)
        self.shards = shards
        lo_me, hi_me = shards[me]
        hs = hi_me - lo_me
        self.hs = hs
        nloc = len(self.works)
        self.nonlast = [i for i, (ri, p) in enumerate(self.works) if p < len(reqs[ri].slices) - 1]
        tab: list[list[int]] = []  # copy-table rows (8 int64)
        i64: list[int] = []  # flat int64 extras (scan tables, slots)

        def add_tab(entries):
            t = _Tab(len(tab), len(entries), max((e[4] * e[5] for e in entries), default=0))
            tab.extend(entries)
            return t

        # a2a #1 send: per dst, per multi req (plan order): non-last local slices'
        # (M, C) shard, then the owner's X0 shard.
        # Cross-rank counts (identical on every rank): elements src sends dst in
        # a2a #1, halo rows src sends dst, local works per rank.
        def c1(src, dst):
            hsj = shards[dst][1] - shards[dst][0]
            n = 0
            for ri in self.mreqs:
                r = reqs[ri]
                n += sum(1 for s in r.slices[:-1] if s.rank == src) * 2 * hsj * _DD
                n += hsj * _DD if r.owner == src else 0
            return n

        def ch(src, dst):
            n = 0
            for ri in self.mreqs:
                sl = reqs[ri].slices
                n += 1 if (reqs[ri].owner == src and sl[0].rank == dst) else 0
                n += sum(1 for p in range(len(sl) - 1) if sl[p].rank == src and sl[p + 1].rank == dst)
            return n

        nloc_of = [sum(1 for ri in self.mreqs for s in reqs[ri].slices if s.rank == r) for r in range(W)]
        self.base1 = [sum(c1(src, j) for src in range(me)) for j in range(W)]
        self.baseh = [sum(ch(src, j) for src in range(me)) for j in range(W)]
        mc_e, x0_e, s1, pmc_e, px0_e = [], [], [], [], []
        off = 0
        for j, (lo, hi) in enumerate(shards):
            n0 = off
            hsj = hi - lo
            for ri in self.mreqs:
                r = reqs[ri]
                for p, s in enumerate(r.slices[:-1]):
                    if s.rank == me and hsj:
                        i = self.lw[(ri, p)]
                        e = [2 * i * H * _DD + lo * _DD, H * _DD, off, hsj * _DD, 2, hsj * _DD, 0, 0]
                        mc_e.append(e)
                        pmc_e.append(e[:2] + [self.base1[j] + off - n0] + e[3:7] + [j])
                        off += 2 * hsj * _DD
                if r.owner == me and hsj:
                    q = self.owned.index(ri)
                    x0_e.append([lo * _DD, 0, off, 0, 1, hsj * _DD, q, 0])
                    px0_e.append([lo * _DD, 0, self.base1[j] + off - n0, 0, 1, hsj * _DD, q, j])
                    off += hsj * _DD
            s1.append(off - n0)
        self.send1_splits = s1
        self.t_mc = add_tab(mc_e)
        self.t_x0 = add_tab(x0_e)
        self.t_pmc = add_tab(pmc_e)
        self.t_px0 = add_tab(px0_e)
        # a2a #1 recv and the scan tables (my head shard of every multi request)
        S = len(self.mreqs)
        self.maxc = max((len(reqs[ri].slices) for ri in self.mreqs), default=1) + 2  # +2: scan prefetch
        moff = [[0] * self.maxc for _ in range(S)]
        xoff = [[0] * self.maxc for _ in range(S)]
        ioff = [0] * S
        r1 = []
        off = 0
        for src in range(W):
            n0 = off
            for si, ri in enumerate(self.mreqs):
                r = reqs[ri]
                for p, s in enumerate(r.slices[:-1]):
                    if s.rank == src and hs:
                        moff[si][p] = off
                        off += 2 * hs * _DD
                if r.owner == src and hs:
                    ioff[si] = off
                    off += hs * _DD
            r1.append(off - n0)
        self.recv1_splits = r1
        # a2a #2 send: per dst, per multi req, slices on dst: my shard of X_p
        s2 = []
        dpeer = [[0] * self.maxc for _ in range(S)]
        doff = [[0] * self.maxc for _ in range(S)]
        off = 0
        for dst in range(W):
            n0 = off
            base2 = sum(nloc_of[dst] * (shards[j][1] - shards[j][0]) * _DD for j in range(me))
            i_dst = 0
            for si, ri in enumerate(self.mreqs):
                for p, s in enumerate(reqs[ri].slices):
                    if s.rank == dst:
                        if hs:
                            xoff[si][p] = off
                            dpeer[si][p] = dst
                            doff[si][p] = base2 + i_dst * hs * _DD
                            off += hs * _DD
                        i_dst += 1
            s2.append(off - n0)
        self.send2_splits = s2
        # a2a #2 recv: per src shard, per local work: scatter into the state slot
        un_e, r2 = [], []
        off = 0
        for src, (lo, hi) in enumerate(shards):
            n0 = off
            hsj = hi - lo
            for i, (ri, p) in enumerate(self.works):
                if hsj:
                    un_e.append([off, 0, lo * _DD, 0, 1, hsj * _DD, 0, i])
                    off += hsj * _DD
            r2.append(off - n0)
        self.recv2_splits = r2
        self.t_un = add_tab(un_e)
        # halo a2a: send per dst (owner halo0 of slice 0, tails of slice p -> p+1)
        self.halo_send, self.halo_recv = [], []  # [(kind, key)] in send / recv order
        hs_split, hr_split = [], []
        for dst in range(W):
            c = 0
            for ri in self.mreqs:
                sl = reqs[ri].slices
                if reqs[ri].owner == me and sl[0].rank == dst:
                    self.halo_send.append(("x0", self.owned.index(ri)))
                    c += 1
                for p in range(len(sl) - 1):
                    if sl[p].rank == me and sl[p + 1].rank == dst:
                        self.halo_send.append(("tail", self.lw[(ri, p)]))
                        c += 1
            hs_split.append(c)
        for src in range(W):
            c = 0
            for ri in self.mreqs:
                sl = reqs[ri].slices
                if reqs[ri].owner == src and sl[0].rank == me:
                    self.halo_recv.append(self.lw[(ri, 0)])
                    c += 1
                for p in range(len(sl) - 1):
                    if sl[p].rank == src and sl[p + 1].rank == me:
                        self.halo_recv.append(self.lw[(ri, p + 1)])
                        c += 1
            hr_split.append(c)
        self.halo_send_rows, self.halo_recv_rows = hs_split, hr_split
        # DSA gather: per rank, tokens of its non-last slices of multi requests
        sends = [0] * W
        for ri in self.mreqs:
            for s in reqs[ri].slices[:-1]:
                sends[s.rank] += s.tokens
        self.dsa_max_send = max(sends) if sends else 0
        # upload: copy table, scan tables, cu (int32), slots
        self._tab_rows = len(tab)
        flat = [x for e in tab for x in e]
        self._o_moff = len(flat)
        flat += [x for row in moff for x in row]
        self._o_xoff = len(flat)
        flat += [x for row in xoff for x in row]
        self._o_ioff = len(flat)
        flat += ioff
        self._o_dpeer = len(flat)
        flat += [x for row in dpeer for x in row]
        self._o_doff = len(flat)
        flat += [x for row in doff for x in row]
        self._o_x0slot = len(flat)
        xs0 = list(x0_slots) if x0_slots is not None else [-1] * len(self.owned)
        assert len(xs0) == len(self.owned), (xs0, self.owned)
        flat += xs0 if xs0 else [-1]
        self._o_ar = len(flat)
        flat += list(range(max(nloc, 1)))
        host = torch.tensor(flat or [0], dtype=torch.int64).pin_memory()
        self.i64 = host.to(self.dev, non_blocking=True)
        c32 = [len(reqs[ri].slices) for ri in self.mreqs] or [0]
        cu = []
        for ri, p in self.works:
            cu += [0, reqs[ri].slices[p].tokens]
        self.i32 = (
            torch.tensor(c32 + (cu or [0, 0]), dtype=torch.int32).pin_memory().to(self.dev, non_blocking=True)
        )
        self.cnt = self.i32[:S] if S else self.i32[:1]
        self._cu0 = len(c32)
        self.tab = self.i64[: self._tab_rows * _NF].view(-1, _NF) if tab else self.i64[:_NF]
        self.moff = self.i64[self._o_moff : self._o_xoff]
        self.xoff = self.i64[self._o_xoff : self._o_ioff]
        self.ioff = self.i64[self._o_ioff : self._o_dpeer]
        self.dpeer = self.i64[self._o_dpeer : self._o_doff]
        self.doff = self.i64[self._o_doff : self._o_x0slot]
        self.x0slot = self.i64[self._o_x0slot : self._o_ar]
        self.arange = self.i64[self._o_ar : self._o_ar + max(nloc, 1)]
        self._tabs: dict = {}  # lazily built per-call tables (strides known at call time)
        f32 = torch.float32
        self.stage = torch.empty((max(2 * nloc, 1), H, _D, _D), dtype=f32, device=self.dev)
        self.send1 = torch.empty(max(sum(s1), 1), dtype=f32, device=self.dev)
        self.recv1 = torch.empty(max(sum(r1), 1), dtype=f32, device=self.dev)
        self.send2 = torch.empty(max(sum(s2), 1), dtype=f32, device=self.dev)
        self.recv2 = torch.empty(max(sum(r2), 1), dtype=f32, device=self.dev)
        self.Xl = torch.empty((max(nloc, 1), H, _D, _D), dtype=f32, device=self.dev)
        self.eye = torch.eye(_D, dtype=f32, device=self.dev).expand(1, H, _D, _D).contiguous()

    def cu(self, i: int) -> torch.Tensor:
        return self.i32[self._cu0 + 2 * i : self._cu0 + 2 * i + 2]

    def tabview(self, t: _Tab) -> torch.Tensor:
        return self.tab[t.off : t.off + max(t.n, 1)]

    def upload_extra(self, key, entries: list[list[int]]) -> tuple[torch.Tensor, int, int]:
        """Lazily built copy table (per-call strides), cached for the step."""
        got = self._tabs.get(key)
        if got is None:
            maxn = max((e[4] * e[5] for e in entries), default=0)
            t = torch.tensor([x for e in entries for x in e] or [0] * _NF, dtype=torch.int64)
            got = (t.pin_memory().to(self.dev, non_blocking=True).view(-1, _NF), len(entries), maxn)
            self._tabs[key] = got
        return got

    def slots_tensor(self, state_indices: torch.Tensor, seqs: list[int]) -> torch.Tensor:
        """Device slots of the local works from the layer's state-index tensor
        (one index_select; seqs = batch row of each local work)."""
        key = ("seqs", tuple(seqs))
        idx = self._tabs.get(key)
        if idx is None:
            idx = torch.tensor(seqs or [0], dtype=torch.int64).pin_memory().to(self.dev, non_blocking=True)
            self._tabs[key] = idx
        return state_indices.index_select(0, idx)


# --- KDA: conv halo --------------------------------------------------------------


def conv_halo_xk(
    xs: XkStep,
    *,
    mixed_qkv: torch.Tensor | None,  # [T, C] pre-conv rows of this rank's batch (stride(1) == 1)
    conv_state: torch.Tensor | None,  # [slots, C, width] dim-first view (stride(1) == 1)
    slots: torch.Tensor | None,  # [n_local] device state slots of the local works
    group,
    symm: XkSymm | None = None,
) -> None:
    """Each local work's short-conv state (the previous slice's last ``width``
    pre-conv rows; slice 0: the owner's conv state at ctx, zeros if ctx 0) by one
    all_to_all, written into the work's conv-state slot. Bitwise the prototype's
    (pf_cp.conv_halo_a2a + kda_layer_cp halo writes): pure copies."""
    if not xs.active:
        return
    w = xs.width
    if conv_state is None:
        C, cdt = 0, torch.bfloat16
    else:
        C, cdt = conv_state.shape[1], conv_state.dtype
    if conv_state is None and xs.halo_send_rows and sum(xs.halo_send_rows):
        raise AssertionError("PFXK halo: sending rank needs its conv state")
    if C == 0:
        # a rank without local works: its splits are all zero
        assert not xs.works and not xs.owned
        if symm is not None:
            symm.next("halo")
            symm.barrier()
            return
        e = torch.empty(0, dtype=cdt, device=xs.dev)
        dist.all_to_all_single(e, e, [0] * xs.world, [0] * xs.world, group=group)
        return
    ccs = conv_state.stride(1)  # channel stride (1: dim-first [slots, C, w] in memory as [slots, w, C])
    row = w * C
    send = torch.empty(max(sum(xs.halo_send_rows), 1) * row, dtype=cdt, device=xs.dev)
    recv = torch.empty(max(sum(xs.halo_recv_rows), 1) * row, dtype=cdt, device=xs.dev)
    csr = conv_state.stride(2)
    t_e, x_e = [], []
    for n, (kind, key) in enumerate(xs.halo_send):
        if kind == "tail":
            assert xs.rows is not None and mixed_qkv is not None
            hi = xs.rows[key][1]
            t_e.append([(hi - w) * mixed_qkv.stride(0), mixed_qkv.stride(0), n * row, C, w, C, 0, 0])
        else:
            x_e.append([0, csr, n * row, C, w, C, key, 0])
    if symm is not None:
        _halo_symm(xs, symm, mixed_qkv, conv_state, slots, t_e, x_e, row, C, csr, ccs)
        return
    if t_e:
        assert mixed_qkv.stride(1) == 1
        tt, nt, mt = xs.upload_extra(("halo_t", mixed_qkv.stride(0), C), t_e)
        _rowcopy(mixed_qkv, send, tt, nt, mt)
    if x_e:
        tx, nx, mx = xs.upload_extra(("halo_x", csr, C), x_e)
        _rowcopy(conv_state, send, tx, nx, mx, sslot=xs.x0slot, sss=conv_state.stride(0), scs=ccs)
    dist.all_to_all_single(
        recv[: sum(xs.halo_recv_rows) * row],
        send[: sum(xs.halo_send_rows) * row],
        [n * row for n in xs.halo_recv_rows],
        [n * row for n in xs.halo_send_rows],
        group=group,
    )
    if xs.halo_recv:
        assert slots is not None
        u_e = [[n * row, C, 0, csr, w, C, 0, i] for n, i in enumerate(xs.halo_recv)]
        tu, nu, mu = xs.upload_extra(("halo_u", csr, C), u_e)
        _rowcopy(recv, conv_state, tu, nu, mu, dslot=slots, dss=conv_state.stride(0), dcs=ccs)


def _halo_symm(xs, symm, mixed_qkv, conv_state, slots, t_e, x_e, row, C, csr, ccs=1):
    nrecv = sum(xs.halo_recv_rows) * row
    assert nrecv <= symm.caps["halo"], (nrecv, symm.caps)
    par, off = symm.next("halo")
    R = symm.local("halo", par, conv_state.dtype, max(nrecv, 1))
    # send entry n goes to dst j at row (baseh[j] + rank of n among my rows to j)
    dst_of, rel = [], []
    cnt = [0] * xs.world
    acc = 0
    for j, nrows in enumerate(xs.halo_send_rows):
        for _ in range(nrows):
            dst_of.append(j)
            rel.append(xs.baseh[j] + cnt[j])
            cnt[j] += 1
        acc += nrows
    kinds = [k for k, _ in xs.halo_send]
    it, ix = iter(t_e), iter(x_e)
    pt, px = [], []
    for n, kind in enumerate(kinds):
        e = list(next(it) if kind == "tail" else next(ix))
        e[2] = rel[n] * row
        e[7] = dst_of[n]
        (pt if kind == "tail" else px).append(e)
    if pt:
        tt, nt, mt = xs.upload_extra(("phalo_t", mixed_qkv.stride(0), C), pt)
        _rowcopy(mixed_qkv, R, tt, nt, mt, peers=symm.peers, region_off=off)
    if px:
        tx, nx, mx = xs.upload_extra(("phalo_x", csr, C), px)
        _rowcopy(conv_state, R, tx, nx, mx, sslot=xs.x0slot, sss=conv_state.stride(0),
                 peers=symm.peers, region_off=off, scs=ccs)  # fmt: skip
    symm.barrier()
    if xs.halo_recv:
        assert slots is not None
        u_e = [[n * row, C, 0, csr, xs.width, C, 0, i] for n, i in enumerate(xs.halo_recv)]
        tu, nu, mu = xs.upload_extra(("halo_u", csr, C), u_e)
        _rowcopy(R, conv_state, tu, nu, mu, dslot=slots, dss=conv_state.stride(0), dcs=ccs)


# --- KDA: cross-rank scan ----------------------------------------------------------


@dataclass
class XkKdaWork:
    """Inputs of one local work (XkStep.works order). Non-last slices need
    q / k / v / g [1, n, H, D] bf16 contiguous and beta [1, n, H]; the owner's
    last slice needs nothing (its X0 is read from ``x0_state`` by slot)."""

    q: torch.Tensor | None = None
    k: torch.Tensor | None = None
    v: torch.Tensor | None = None
    g: torch.Tensor | None = None
    beta: torch.Tensor | None = None
    out: torch.Tensor | None = None  # [1, n, H, D] scratch for K1 (not read)


def kda_cp_scan(
    xs: XkStep,
    works: list[XkKdaWork],
    *,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    workspace: torch.Tensor,
    x0_state: torch.Tensor | None,  # [slots, H, D, D] recurrent state (owner: X0 source)
    out_state: torch.Tensor | None = None,  # [slots, H, D, D]: X_p written at out_slots
    out_slots: torch.Tensor | None = None,  # [n_local] device slots
    group=None,
    timers: dict | None = None,
    symm: XkSymm | None = None,
) -> torch.Tensor | None:
    """pf_cp.kda_cp_layer(run_output=False) + the state-slot writes, fused.
    Writes each local work's fp32 initial state X_p into ``out_state[out_slots[i]]``
    (cast to its dtype) or, without ``out_state``, returns xs.Xl [n_local, H, D, D]
    (valid until the next call)."""
    if not xs.active:
        return None
    assert len(works) == len(xs.works)
    H = xs.H
    E = kda_segscan._EXACT_STATE
    tick = _Ticker(timers)
    if xs.nonlast:
        kda_segscan.load_extension()
        op = torch.ops.k3_flashkda_split.fwd
        A_log = A_log.contiguous()
        dt_bias = dt_bias.view(-1, _D).contiguous()
        scale = _D**-0.5
        dual = _trans_dual()  # per call (A/B arms), cached until os.environ changes
        for i in xs.nonlast:
            w = works[i]
            cu = xs.cu(i)
            bv = kda_segscan._beta_view(w.beta)
            if dual:
                # K1 + one K2 grid for both transitions: stage[2i] = M_p,
                # stage[2i + 1] = C_p (bitwise the split passes below).
                op(w.q, w.k, w.v, w.g, bv, scale, w.out, workspace, A_log, dt_bias,
                   lower_bound, xs.eye, xs.stage[2 * i : 2 * i + 2], cu, None, None,
                   1 | E | kda_segscan._MODE_NO_OUT | kda_segscan._MODE_DUAL)  # fmt: skip
                continue
            op(w.q, w.k, w.v, w.g, bv, scale, w.out, workspace, A_log, dt_bias,
               lower_bound, None, None, cu, None, None, 1)
            op(w.q, w.k, w.v, w.g, bv, scale, w.out, workspace, A_log, dt_bias,
               lower_bound, None, xs.stage[2 * i + 1 : 2 * i + 2], cu, None, None,
               E | kda_segscan._MODE_NO_OUT)
            op(w.q, w.k, w.v, w.g, bv, scale, w.out, workspace, A_log, dt_bias,
               lower_bound, xs.eye, xs.stage[2 * i : 2 * i + 1], cu, None, None,
               E | kda_segscan._MODE_NO_OUT | kda_segscan._MODE_ZERO_V)  # fmt: skip
    tick("transitions")
    if symm is not None:
        return _kda_scan_symm(xs, symm, x0_state, out_state, out_slots, tick)
    _rowcopy(xs.stage, xs.send1, xs.tabview(xs.t_mc), xs.t_mc.n, xs.t_mc.maxn)
    if xs.t_x0.n:
        assert x0_state is not None
        _rowcopy(x0_state, xs.send1, xs.tabview(xs.t_x0), xs.t_x0.n, xs.t_x0.maxn,
                 sslot=xs.x0slot, sss=x0_state.stride(0))  # fmt: skip
    tick("pack")
    dist.all_to_all_single(
        xs.recv1[: sum(xs.recv1_splits)], xs.send1[: sum(xs.send1_splits)],
        xs.recv1_splits, xs.send1_splits, group=group,
    )  # fmt: skip
    tick("a2a1")
    if xs.hs and xs.mreqs and _SCAN_MODE.startswith("fma"):
        bv = int(_SCAN_MODE[3:].rstrip("u") or 4)
        _xk_scan_fma_kernel[(xs.hs, _D // bv, len(xs.mreqs))](
            xs.recv1, xs.send2, xs.moff, xs.xoff, xs.ioff, xs.cnt, xs.dpeer, xs.doff, xs.dpeer, 0,
            xs.hs * _DD, MAXC=xs.maxc, D=_D, BV=bv, KU=128 if _SCAN_MODE.endswith("u") else 16,
            PUT=False, num_warps=4,
        )  # fmt: skip
    elif xs.hs and xs.mreqs:
        kern = _xk_scan_reg_kernel if _SCAN_MODE == "reg" else _xk_scan_kernel
        kern[(xs.hs, _D // 16, len(xs.mreqs))](
            xs.recv1, xs.send2, xs.moff, xs.xoff, xs.ioff, xs.cnt, xs.hs * _DD,
            MAXC=xs.maxc, D=_D, BV=16, BK=64,
            num_warps=8 if _SCAN_MODE in ("v1w8", "reg") else 4, num_stages=2,
        )  # fmt: skip
    tick("scan")
    dist.all_to_all_single(
        xs.recv2[: sum(xs.recv2_splits)], xs.send2[: sum(xs.send2_splits)],
        xs.recv2_splits, xs.send2_splits, group=group,
    )  # fmt: skip
    tick("a2a2")
    if out_state is not None:
        assert out_slots is not None and out_state[0].is_contiguous()
        _rowcopy(xs.recv2, out_state, xs.tabview(xs.t_un), xs.t_un.n, xs.t_un.maxn,
                 dslot=out_slots, dss=out_state.stride(0))  # fmt: skip
        tick("unpack")
        return None
    _rowcopy(xs.recv2, xs.Xl, xs.tabview(xs.t_un), xs.t_un.n, xs.t_un.maxn,
             dslot=xs.arange, dss=H * _DD)  # fmt: skip
    tick("unpack")
    return xs.Xl[: len(xs.works)]


def _kda_scan_symm(xs, symm, x0_state, out_state, out_slots, tick):
    n1, n2 = sum(xs.recv1_splits), sum(xs.recv2_splits)
    assert n1 <= symm.caps["r1"] and n2 <= symm.caps["r2"], (n1, n2, symm.caps)
    par1, off1 = symm.next("r1")
    par2, off2 = symm.next("r2")
    R1 = symm.local("r1", par1, torch.float32, max(n1, 1))
    R2 = symm.local("r2", par2, torch.float32, max(n2, 1))
    _rowcopy(xs.stage, R1, xs.tabview(xs.t_pmc), xs.t_pmc.n, xs.t_pmc.maxn,
             peers=symm.peers, region_off=off1)  # fmt: skip
    if xs.t_px0.n:
        assert x0_state is not None
        _rowcopy(x0_state, R1, xs.tabview(xs.t_px0), xs.t_px0.n, xs.t_px0.maxn,
                 sslot=xs.x0slot, sss=x0_state.stride(0), peers=symm.peers, region_off=off1)  # fmt: skip
    tick("pack")
    symm.barrier()
    tick("a2a1")
    if xs.hs and xs.mreqs and _SCAN_MODE.startswith("fma"):
        bv = int(_SCAN_MODE[3:].rstrip("u") or 4)
        _xk_scan_fma_kernel[(xs.hs, _D // bv, len(xs.mreqs))](
            R1, xs.send2, xs.moff, xs.xoff, xs.ioff, xs.cnt, xs.dpeer, xs.doff, symm.peers, off2,
            xs.hs * _DD, MAXC=xs.maxc, D=_D, BV=bv, KU=128 if _SCAN_MODE.endswith("u") else 16,
            PUT=True, num_warps=4,
        )  # fmt: skip
    elif xs.hs and xs.mreqs:
        _xk_scan_put_kernel[(xs.hs, _D // 16, len(xs.mreqs))](
            R1, xs.send2, xs.moff, xs.xoff, xs.ioff, xs.cnt, xs.dpeer, xs.doff, symm.peers, off2,
            xs.hs * _DD, MAXC=xs.maxc, D=_D, BV=16, BK=64, num_warps=8, num_stages=2,
        )  # fmt: skip
    tick("scan")
    symm.barrier()
    tick("a2a2")
    dst, slots, dss = (out_state, out_slots, None) if out_state is not None else (xs.Xl, xs.arange, None)
    _rowcopy(R2, dst, xs.tabview(xs.t_un), xs.t_un.n, xs.t_un.maxn, dslot=slots,
             dss=dst.stride(0))  # fmt: skip
    tick("unpack")
    return None if out_state is not None else xs.Xl[: len(xs.works)]


class _Ticker:
    """Optional per-phase CUDA events (bench only)."""

    def __init__(self, timers):
        self.t = timers
        if timers is not None:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            timers.setdefault("_ev", []).append(("start", e))

    def __call__(self, name):
        if self.t is not None:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self.t["_ev"].append((name, e))


# --- DSA: new-KV rows of the helper slices -------------------------------------------


def dsa_gather_xk(
    xs: XkStep,
    parts: list[torch.Tensor],  # [T, c_i] row blocks of this rank's tokens (stride(1) == 1)
    recv_index: torch.Tensor | None,  # rows of the gathered [world * max_send, C] this rank inserts
    group,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor | None:
    """all_gather of every rank's non-last-slice rows (parts concatenated along
    columns, rows padded to the step's max send), then index_select of the rows
    this rank inserts. Same bytes as pf_cp.dsa_gather_insert's gather; the pack is
    one row-block copy kernel per part instead of a torch.cat per slice."""
    m = xs.dsa_max_send
    if m == 0:
        return None
    C = sum(p.shape[-1] for p in parts) if parts else 0
    assert C > 0, "every rank passes its parts (shapes) even with nothing to send"
    dev = parts[0].device
    send = torch.empty((m, C), dtype=parts[0].dtype, device=dev)
    c0 = 0
    for pi, p in enumerate(parts):
        assert p.stride(1) == 1 or p.shape[1] == 1
        ent, off = [], 0
        for i in xs.nonlast:
            lo, hi = xs.rows[i]
            ent.append([lo * p.stride(0), p.stride(0), off * C + c0, C, hi - lo, p.shape[1], 0, 0])
            off += hi - lo
        if ent:
            t, n, mx = xs.upload_extra(("dsa", pi, p.stride(0), p.shape[1], C, c0), ent)
            _rowcopy(p, send, t, n, mx)
        c0 += p.shape[1]
    allr = torch.empty((xs.world * m, C), dtype=send.dtype, device=dev)
    dist.all_gather_into_tensor(allr, send, group=group)
    if recv_index is None:
        return None
    return allr.index_select(0, recv_index)


def dsa_recv_index_default(xs: XkStep) -> list[int]:
    """Gathered-row indices this rank inserts, in token order per request:
    the owner every non-last slice, helper slice p the slices before p."""
    plan, me = xs.plan, xs.rank
    m = xs.dsa_max_send
    offs = [0] * xs.world
    where = {}
    for ri in xs.mreqs:
        for p, s in enumerate(plan.reqs[ri].slices[:-1]):
            where[(ri, p)] = s.rank * m + offs[s.rank]
            offs[s.rank] += s.tokens
    idx = []
    for ri in xs.mreqs:
        sl = plan.reqs[ri].slices
        mine = [p for p, s in enumerate(sl) if s.rank == me]
        if not mine:
            continue
        upto = len(sl) - 1 if plan.reqs[ri].owner == me else max(mine)
        for p in range(min(upto, len(sl) - 1)):
            base = where[(ri, p)]
            idx += list(range(base, base + sl[p].tokens))
    return idx


# --- DSA: context KV, broadcast + prefetch ----------------------------------------------


def _block_views(t: torch.Tensor, nblocks: int, b: int) -> list[torch.Tensor]:
    """Contiguous pieces of manager block ``b`` of a cache tensor whose dim 0 or
    1 is the (kernel) block dim (PfcpRunner._block_dim)."""
    for dim in range(min(2, t.dim())):
        if t.shape[dim] >= nblocks and t.shape[dim] % nblocks == 0:
            f = t.shape[dim] // nblocks
            if dim == 0:
                v = [t[b * f : (b + 1) * f]]
            else:
                v = [t[i, b * f : (b + 1) * f] for i in range(t.shape[0])]
            assert all(x.is_contiguous() for x in v)
            return v
    raise ValueError(f"PFXK: no block dim of {nblocks} in {tuple(t.shape)}")


class CtxShipper:
    """Owner context KV [0, ctx) -> every rank of the group by NCCL broadcast,
    per DSA layer, on a side stream with its own communicator (``group`` must be
    a separate process group over the DP ranks: concurrent collectives on one
    communicator from two streams can deadlock). Helpers receive into their
    temporary blocks; ranks that are neither owner nor helper receive into a
    scratch block. ``start`` enqueues the whole step at step start (after the
    current stream's prior work); ``wait(layer)`` makes the current stream wait
    for that layer only, so later layers' shipping overlaps earlier layers'
    compute."""

    def __init__(self, group, device):
        self.group = group
        self.dev = torch.device(device)
        self.stream = torch.cuda.Stream(device=self.dev)
        self.events: dict[str, torch.cuda.Event] = {}
        self._scratch: dict = {}

    def _scratch_like(self, v: torch.Tensor) -> torch.Tensor:
        key = (tuple(v.shape), v.dtype)
        s = self._scratch.get(key)
        if s is None:
            s = torch.empty_like(v)
            self._scratch[key] = s
        return s

    AHEAD = int(os.environ.get("PFXK_SHIP_AHEAD", "4"))  # cache names (2 per DSA layer) kept in flight
    # PFCP6: "sync" (default) issues each cache's broadcast on the CURRENT stream right before the layer reads it.
    # "async" (side stream, prefetch) DEADLOCKS with MegaMoE: NCCL kernels on a side stream occupy SMs while the
    # persistent MegaMoE grid of layer 1 waits for its peers (DEP4 eq + u64 hung at layer1/megamoe_in, 4/4 ranks).
    MODE = os.environ.get("PFXK_SHIP", "sync")

    def start(
        self,
        plan,
        layers: list[tuple[str, list[torch.Tensor], dict[int, list[int]]]],
        nblocks: int,  # manager blocks of the cache tensors
        block_size: int,  # tokens per manager block (16384)
    ) -> None:
        """``layers``: (name, cache tensors in manager-block view, blocks) in
        forward order; ``blocks`` maps a plan request index to this rank's block
        ids of that layer's KV group: the owner's context blocks on the owner,
        the helper pseudo request's blocks on a helper (absent: scratch).
        Only the first ``AHEAD`` layers are enqueued here (the host cost of the
        broadcast launches at step start is exposed: the GPU is idle then);
        each ``wait`` enqueues the next pending layer, so the side stream stays
        ``AHEAD`` layers ahead while the launches hide behind the forward."""
        self.events.clear()
        self._pending = []
        self._waited: set = set()
        self._xfer = [(ri, r) for ri, r in enumerate(plan.reqs) if r.multi and r.ctx > 0]
        if not self._xfer:
            return
        self._nblocks, self._bs = nblocks, block_size
        self._pending = list(layers)
        self._names = {name for name, _, _ in layers}
        if self.MODE == "sync":
            return
        self.stream.wait_stream(torch.cuda.current_stream(self.dev))
        self._issue(self.AHEAD)

    def _issue(self, n: int) -> None:
        if not self._pending or n <= 0:
            return
        stream = self.stream if self.MODE != "sync" else torch.cuda.current_stream(self.dev)
        with torch.cuda.stream(stream):
            for _ in range(min(n, len(self._pending))):
                name, tensors, blocks = self._pending.pop(0)
                for ri, r in self._xfer:
                    nb = -(-r.ctx // self._bs)
                    src = dist.get_global_rank(self.group, r.owner) if self.group is not None else r.owner
                    ids = blocks.get(ri)
                    for b in range(nb):
                        for t in tensors:
                            if ids is not None:
                                views = _block_views(t, self._nblocks, ids[b])
                            else:
                                views = [self._scratch_like(v) for v in _block_views(t, self._nblocks, 0)]
                            for v in views:
                                dist.broadcast(v, src=src, group=self.group)
                ev = torch.cuda.Event()
                ev.record(stream)
                self.events[name] = ev

    def wait(self, name: str) -> None:
        """Every rank calls ``wait`` for the same names in the same order (the
        broadcasts are issued from here)."""
        if getattr(self, "_pending", None):
            while name not in self.events and self._pending:
                self._issue(1)
            self._waited.add(name)
            if self.MODE != "sync":
                self._issue(self.AHEAD - sum(1 for n in self.events if n not in self._waited))
        ev = self.events.get(name)
        if ev is not None:
            torch.cuda.current_stream(self.dev).wait_event(ev)

    def wait_all(self) -> None:
        if getattr(self, "_pending", None):
            self._issue(len(self._pending))
        if self.MODE != "sync":
            torch.cuda.current_stream(self.dev).wait_stream(self.stream)
