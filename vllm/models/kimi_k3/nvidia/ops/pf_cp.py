# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill context parallelism across the DP ranks of a DEP prefill group (PFCP prototype).

Problem. Under DEP prefill (TP1 x DPn, EP MegaMoE) every DP rank owns whole requests and
all ranks step in lockstep, so a step costs the busiest rank. A request with tens of
thousands of uncached tokens pins its owner at the full step budget for many steps while
the other ranks run short. PFCP cuts such a request's next chunk into contiguous slices
that fill the other ranks' unused budget of the same step ("water-fill"), so the owner
keeps the request (KV, prefix cache, P->D hand-off) and helpers lend compute.

Per layer type, a slice that starts at token offset s of the chunk needs:
  * KDA (linear attention): the recurrent state at s. The state update is affine in the
    state (ops/kda_segscan.py): over slice p, X_{p+1} = X_p M_p + C_p. Every slice computes
    its (M_p, C_p) with two FlashKDA transition passes, the CP group all-gathers them (plus
    the owner's initial state X_0), every rank runs the same fp32 chain scan, and each slice
    then runs the output pass from its own X_p. Same kernels and arithmetic as the
    single-GPU segment-parallel prefill with the slice boundaries as segment boundaries
    (bitwise equal to it), i.e. within kda_segscan's documented bf16-level deviation from
    one FlashKDA launch.
    The short convolution (kernel 4) needs the previous slice's last 3 pre-conv rows
    (`conv_halo`).
  * DSA (MLA + lightning indexer): the KV / indexer-K of every earlier token: the owner's
    cached context and the earlier slices of this chunk. KV insert is per token and
    deterministic, so gathered rows are bitwise the owner's rows (`kv_allgather`).
  * MoE / dense / norms: per token; the EP all-to-all already serves tokens of any rank.

This module holds the rank-agnostic pieces: the slice planner (run identically on every
rank from the DP exchange) and the per-layer KDA / KV exchanges. Engine / scheduler /
model-runner wiring is not part of the prototype.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

from vllm import env_reads
from vllm.models.kimi_k3.nvidia.ops import kda_segscan

_CHUNK = 16  # FlashKDA chunk: slice boundaries are multiples of it


# --- planner -----------------------------------------------------------------
# The slice planner is pure Python (vllm/v1/core/sched/pf_cp_plan.py): the
# scheduler runs it after the DP exchange and the model runner reads its output.
from vllm.v1.core.sched.pf_cp_plan import CpReq, CpSlice, plan_slices  # noqa: E402,F401


# --- KDA: cross-rank segment scan ---------------------------------------------


class CpKdaBuffers:
    """fp32 [H, D, D] states of one slice and the gathered [k, 3, H, D, D] stack."""

    def __init__(self, heads: int, k_max: int, device):
        f32 = torch.float32
        d = 128
        self.payload = torch.empty((3, heads, d, d), dtype=f32, device=device)
        self.gathered = torch.empty((k_max, 3, heads, d, d), dtype=f32, device=device)
        self.X = torch.empty((k_max, heads, d, d), dtype=f32, device=device)
        self.F = torch.empty((1, heads, d, d), dtype=f32, device=device)
        self.eye = (
            torch.eye(d, dtype=f32, device=device).expand(1, heads, d, d).contiguous()
        )
        self.k_max = k_max


@dataclass
class _ScanPlan:  # the fields kda_segscan.chain_scan reads
    num_seqs: int
    first: torch.Tensor
    count: torch.Tensor


def kda_cp_slice(
    *,
    q: torch.Tensor,  # [1, n, H, D] this rank's slice
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,  # [1, n, H]
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    initial_state: torch.Tensor | None,  # [1, H, D, D] on the first slice's rank
    idx: int,  # this rank's slice index
    nslices: int,
    group: dist.ProcessGroup | None,  # ranks of the slices, in slice order
    bufs: CpKdaBuffers,
    out: torch.Tensor,  # [1, n, H, D] contiguous
    workspace: torch.Tensor,
) -> torch.Tensor:
    """FlashKDA prefill of slice ``idx`` of one sequence; returns this slice's final
    state (fp32 [1, H, D, D]; the last slice's is the sequence's, rounded by the caller
    to the state dtype as FlashKDA stores it)."""
    kda_segscan.load_extension()
    op = torch.ops.k3_flashkda_split.fwd
    n, heads = q.shape[1], q.shape[2]
    dev = q.device
    q, k, v, g = q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous()
    A_log = A_log.contiguous()
    dt_bias = dt_bias.view(-1, q.shape[-1]).contiguous()
    bv = kda_segscan._beta_view(beta)
    scale = q.shape[-1] ** -0.5
    cu = torch.tensor([0, n], dtype=torch.int32, device=dev)
    P = bufs.payload
    M, C, X0 = P[0:1], P[1:2], P[2:3]
    # K1 (token-parallel), then the transition passes C_p (zero state) and M_p
    # (identity state, v = 0): no outputs, exact fp32 states.
    op(q, k, v, g, bv, scale, out, workspace, A_log, dt_bias, lower_bound,
       None, None, cu, None, None, 1)
    op(q, k, v, g, bv, scale, out, workspace, A_log, dt_bias, lower_bound,
       None, C, cu, None, None, kda_segscan._EXACT_STATE | kda_segscan._MODE_NO_OUT)
    op(q, k, v, g, bv, scale, out, workspace, A_log, dt_bias, lower_bound,
       bufs.eye, M, cu, None, None,
       kda_segscan._EXACT_STATE | kda_segscan._MODE_NO_OUT | kda_segscan._MODE_ZERO_V)
    if idx == 0:
        assert initial_state is not None
        X0.copy_(initial_state)
    else:
        X0.zero_()
    G = bufs.gathered[:nslices]
    if nslices > 1:
        dist.all_gather_into_tensor(G.view(-1), P.view(-1), group=group)
    else:
        G[0].copy_(P)
    # The same fp32 chain scan as the single-GPU segment-parallel prefill, over the
    # gathered (M_p, C_p) from the owner's X_0 (rounded through bf16 in-kernel).
    Mall = G[:, 0].contiguous()
    Call = G[:, 1].contiguous()
    init = G[0, 2:3].contiguous()
    X = bufs.X[:nslices]
    plan = _ScanPlan(
        1,
        torch.zeros(1, dtype=torch.int32, device=dev),
        torch.full((1,), idx + 1, dtype=torch.int32, device=dev),
    )
    kda_segscan.chain_scan(init, Mall, Call, X, plan)  # type: ignore[arg-type]
    op(q, k, v, g, bv, scale, out, workspace, A_log, dt_bias, lower_bound,
       X[idx:idx + 1], bufs.F, cu, None, None, kda_segscan._EXACT_STATE)
    return bufs.F


# --- KDA: head-sharded all-to-all scan (engine path) -------------------------


@dataclass
class CpKdaWork:
    """One of this rank's slices in a KDA layer of a CP step."""

    req: int  # index of the pooled request in the step plan
    idx: int  # slice index inside the request (the owner's is the last)
    q: torch.Tensor  # [1, n, H, D] bf16 contiguous
    k: torch.Tensor
    v: torch.Tensor
    g: torch.Tensor
    beta: torch.Tensor  # [1, n, H]
    out: torch.Tensor  # [1, n, H, D] contiguous (written)
    # owner only: the request's state before the chunk, [1, H, D, D] (state
    # dtype); sent to the scan ranks as X_0 (rounded through bf16 by the scan)
    initial_state: torch.Tensor | None = None


class CpScanBuffers:
    """Per-device fp32 scratch for the head-sharded exchange: M_p / C_p / X_p of
    up to ``max_local`` local slices and of up to ``max_slices`` slices of the
    rank's head shard."""

    def __init__(self, heads: int, world: int, max_local: int, max_slices: int, device):
        f32 = torch.float32
        d = 128
        self.heads, self.world = heads, world
        self.MC = torch.empty((max_local, 2, heads, d, d), dtype=f32, device=device)
        self.Xl = torch.empty((max_local, heads, d, d), dtype=f32, device=device)
        self.F = torch.empty((max_local, heads, d, d), dtype=f32, device=device)
        self.eye = torch.eye(d, dtype=f32, device=device).expand(1, heads, d, d).contiguous()
        hs = -(-heads // world)
        self.sM = torch.empty((max_slices, hs, d, d), dtype=f32, device=device)
        self.sC = torch.empty((max_slices, hs, d, d), dtype=f32, device=device)
        self.sX = torch.empty((max_slices, hs, d, d), dtype=f32, device=device)
        self.sI = torch.empty((max_slices, hs, d, d), dtype=f32, device=device)
        self.max_local, self.max_slices = max_local, max_slices


def kda_cp_layer(
    *,
    plan,  # pf_cp_plan.CpStepPlan (identical on every rank of `group`)
    works: list[CpKdaWork],  # this rank's slices, in plan.local() order
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    bufs: CpScanBuffers,
    workspace: torch.Tensor,
    group: dist.ProcessGroup | None,
    run_output: bool = True,
) -> list[torch.Tensor]:
    """FlashKDA prefill of this rank's CP slices of one KDA layer. Returns the
    fp32 final state [1, H, D, D] of each work (the owner's last slice holds the
    request's new state; the caller rounds it to the state dtype).

    ``run_output=False`` (engine path, PFCP4): stop after step 4 and return each
    work's fp32 *initial* state X_p [1, H, D, D] (scratch views, valid until the
    next call); the caller writes it into the work's state slot and the stock
    prefill kernels compute outputs and final states from there. The owner's
    last slice then needs no K1 here.

    Every rank of the DP group calls this in every KDA layer of a CP step (ranks
    without slices pass works=[]): two all_to_all_single collectives per layer.
      1. each slice but a request's last runs K1 and the two transition passes
         (M_p, C_p); the owner's last slice runs K1 only;
      2. a2a #1: (M_p, C_p) of head shard j -> rank j; the owner sends X_0's
         shard j (fp32 of the stored state);
      3. rank j runs kda_segscan.chain_scan over its heads for every request at
         once (one launch; per-head programs, so identical arithmetic to the
         all-heads scan: bitwise equal to the all-gather version);
      4. a2a #2: X_p's shard j -> the rank of slice p;
      5. every slice runs the output pass from X_p.
    """
    kda_segscan.load_extension()
    op = torch.ops.k3_flashkda_split.fwd
    rank, world = plan.rank, plan.world
    H = bufs.heads
    D = 128
    E = kda_segscan._EXACT_STATE
    shards = head_shards(H, world)
    dev = bufs.eye.device
    A_log = A_log.contiguous()
    dt_bias = dt_bias.view(-1, D).contiguous()
    reqs = plan.reqs
    assert len(works) <= bufs.max_local
    lw = {(w.req, w.idx): i for i, w in enumerate(works)}
    prep = []
    # 1. K1 + transitions (separate launches per slice: at H = 96 one K2
    # transition grid holds one pseudo-sequence per wave).
    for i, w in enumerate(works):
        last = w.idx == len(reqs[w.req].slices) - 1
        if last and not run_output:
            prep.append(None)
            continue
        n = w.q.shape[1]
        cu = torch.tensor([0, n], dtype=torch.int32, device=dev)
        bv = kda_segscan._beta_view(w.beta)
        scale = D ** -0.5
        prep.append((cu, bv, scale))
        op(w.q, w.k, w.v, w.g, bv, scale, w.out, workspace, A_log, dt_bias,
           lower_bound, None, None, cu, None, None, 1)
        if not last:
            op(w.q, w.k, w.v, w.g, bv, scale, w.out, workspace, A_log, dt_bias,
               lower_bound, None, bufs.MC[i, 1:2], cu, None, None,
               E | kda_segscan._MODE_NO_OUT)
            op(w.q, w.k, w.v, w.g, bv, scale, w.out, workspace, A_log, dt_bias,
               lower_bound, bufs.eye, bufs.MC[i, 0:1], cu, None, None,
               E | kda_segscan._MODE_NO_OUT | kda_segscan._MODE_ZERO_V)
            # The workspace holds this slice's K1 tiles; a later slice's K1
            # overwrites them, so slices on one rank re-run K1 before their
            # output pass (below) unless it is the last local work.
    # 2. a2a #1: send (M, C) shards of non-last slices, X_0 shards for owned reqs.
    send_parts: list[torch.Tensor] = []
    in_splits = []
    for j, (lo, hi) in enumerate(shards):
        cnt = 0
        for ri, r in enumerate(reqs):
            if not r.multi:
                continue
            for p, s in enumerate(r.slices[:-1]):
                if s.rank == rank:
                    send_parts.append(bufs.MC[lw[(ri, p)], :, lo:hi].reshape(-1))
                    cnt += 2 * (hi - lo) * D * D
            if r.owner == rank:
                x0 = works[lw[(ri, len(r.slices) - 1)]].initial_state
                assert x0 is not None
                send_parts.append(x0[0, lo:hi].float().reshape(-1))
                cnt += (hi - lo) * D * D
        in_splits.append(cnt)
    lo_me, hi_me = shards[rank]
    hs = hi_me - lo_me
    out_splits = []
    for src in range(world):
        cnt = 0
        for r in reqs:
            if not r.multi:
                continue
            cnt += sum(1 for s in r.slices[:-1] if s.rank == src) * 2 * hs * D * D
            if r.owner == src:
                cnt += hs * D * D
        out_splits.append(cnt)
    send = (
        torch.cat(send_parts)
        if send_parts
        else torch.empty(0, dtype=torch.float32, device=dev)
    )
    recv = torch.empty(sum(out_splits), dtype=torch.float32, device=dev)
    dist.all_to_all_single(recv, send, out_splits, in_splits, group=group)
    # 3. scan my head shard of every multi-slice request.
    mreqs = [ri for ri, r in enumerate(reqs) if r.multi]
    first, count = [], []
    base = {}
    pos = 0
    for ri in mreqs:
        base[ri] = pos
        first.append(pos)
        count.append(len(reqs[ri].slices))
        pos += len(reqs[ri].slices)
    assert pos <= bufs.max_slices
    if hs > 0 and mreqs:
        sM, sC, sX = bufs.sM[:pos, :hs], bufs.sC[:pos, :hs], bufs.sX[:pos, :hs]
        sI = bufs.sI[: len(mreqs), :hs]
        off = 0
        for src in range(world):
            for qi, ri in enumerate(mreqs):
                r = reqs[ri]
                for p, s in enumerate(r.slices[:-1]):
                    if s.rank == src:
                        blk = recv[off : off + 2 * hs * D * D].view(2, hs, D, D)
                        sM[base[ri] + p].copy_(blk[0])
                        sC[base[ri] + p].copy_(blk[1])
                        off += 2 * hs * D * D
                if r.owner == src:
                    sI[qi].copy_(recv[off : off + hs * D * D].view(hs, D, D))
                    off += hs * D * D
        sM, sC, sX = sM.contiguous(), sC.contiguous(), sX.contiguous()
        sp = _ScanPlan(
            len(mreqs),
            torch.tensor(first, dtype=torch.int32, device=dev),
            torch.tensor(count, dtype=torch.int32, device=dev),
        )
        kda_segscan.chain_scan(sI.contiguous(), sM, sC, sX, sp)  # type: ignore[arg-type]
    # 4. a2a #2: X_p shard back to the rank of slice p.
    send_parts = []
    in_splits = []
    for dst in range(world):
        cnt = 0
        for ri in mreqs:
            for p, s in enumerate(reqs[ri].slices):
                if s.rank == dst and hs > 0:
                    send_parts.append(sX[base[ri] + p].reshape(-1))
                    cnt += hs * D * D
        in_splits.append(cnt)
    out_splits = []
    for src, (lo, hi) in enumerate(shards):
        cnt = 0
        for ri in mreqs:
            cnt += sum(1 for s in reqs[ri].slices if s.rank == rank) * (hi - lo) * D * D
        out_splits.append(cnt)
    send = (
        torch.cat(send_parts)
        if send_parts
        else torch.empty(0, dtype=torch.float32, device=dev)
    )
    recv = torch.empty(sum(out_splits), dtype=torch.float32, device=dev)
    dist.all_to_all_single(recv, send, out_splits, in_splits, group=group)
    off = 0
    for src, (lo, hi) in enumerate(shards):
        n = (hi - lo) * D * D
        for ri in mreqs:
            for p, s in enumerate(reqs[ri].slices):
                if s.rank == rank:
                    bufs.Xl[lw[(ri, p)], lo:hi].copy_(recv[off : off + n].view(hi - lo, D, D))
                    off += n
    if not run_output:
        return [bufs.Xl[i : i + 1] for i in range(len(works))]
    # 5. output passes. The workspace holds the K1 tiles of the last local work
    # (K1 ran last for it); every other work re-runs K1 first.
    finals: list[torch.Tensor | None] = [None] * len(works)
    order = list(range(len(works)))[::-1]
    for t, i in enumerate(order):
        w = works[i]
        cu, bv, scale = prep[i]
        assert reqs[w.req].multi, "one-slice chunks run the stock prefill path"
        if t > 0:
            op(w.q, w.k, w.v, w.g, bv, scale, w.out, workspace, A_log, dt_bias,
               lower_bound, None, None, cu, None, None, 1)
        F = bufs.F[i : i + 1]
        op(w.q, w.k, w.v, w.g, bv, scale, w.out, workspace, A_log, dt_bias,
           lower_bound, bufs.Xl[i : i + 1], F, cu, None, None, E)
        finals[i] = F
    return finals  # type: ignore[return-value]


def head_shards(heads: int, world: int) -> list[tuple[int, int]]:
    from vllm.v1.core.sched.pf_cp_plan import head_shards as _hs

    return _hs(heads, world)


def conv_halo(
    x: torch.Tensor,  # [n, C] this slice's pre-conv rows
    idx: int,
    nslices: int,
    group: dist.ProcessGroup | None,
    width: int = 3,
) -> torch.Tensor:
    """The previous slice's last ``width`` pre-conv rows (the short-conv state of this
    slice), gathered over the CP group; slice 0 returns its own (unused) rows."""
    tail = x[-width:].contiguous()
    if nslices == 1:
        return tail
    allt = torch.empty((nslices,) + tuple(tail.shape), dtype=x.dtype, device=x.device)
    dist.all_gather_into_tensor(allt.view(-1), tail.view(-1), group=group)
    return allt[idx - 1] if idx > 0 else tail


# --- DSA: KV / indexer-K gather ------------------------------------------------


def conv_halo_a2a(
    *,
    plan,  # pf_cp_plan.CpStepPlan
    tails: list[torch.Tensor],  # per local work (plan.local() order): its last `width` pre-conv rows [width, C]
    halo0: dict[int, torch.Tensor],  # owner: req index -> its stored pre-conv rows before the chunk [width, C]
    width: int,
    channels: int,
    dtype: torch.dtype,
    device,
    group: dist.ProcessGroup | None,
) -> list[torch.Tensor]:
    """The short-conv halo (the previous slice's last ``width`` pre-conv rows, or
    the owner's conv state for slice 0) of each local work, by one all_to_all.
    Every rank of the DP group calls it in every KDA layer of a CP step."""
    rank, world, reqs = plan.rank, plan.world, plan.reqs
    local = plan.local()
    lw = {key: i for i, key in enumerate(local)}
    row = width * channels
    send_parts, in_splits = [], []
    for dst in range(world):
        cnt = 0
        for ri, r in enumerate(reqs):
            if not r.multi:
                continue
            sl = r.slices
            if r.owner == rank and sl[0].rank == dst:
                send_parts.append(halo0[ri].reshape(-1))
                cnt += row
            for p in range(len(sl) - 1):
                if sl[p].rank == rank and sl[p + 1].rank == dst:
                    send_parts.append(tails[lw[(ri, p)]].reshape(-1))
                    cnt += row
        in_splits.append(cnt)
    out_splits = []
    for src in range(world):
        cnt = 0
        for r in reqs:
            if not r.multi:
                continue
            sl = r.slices
            if r.owner == src and sl[0].rank == rank:
                cnt += row
            for p in range(len(sl) - 1):
                if sl[p].rank == src and sl[p + 1].rank == rank:
                    cnt += row
        out_splits.append(cnt)
    send = torch.cat(send_parts) if send_parts else torch.empty(0, dtype=dtype, device=device)
    recv = torch.empty(sum(out_splits), dtype=dtype, device=device)
    dist.all_to_all_single(recv, send, out_splits, in_splits, group=group)
    out: list[torch.Tensor | None] = [None] * len(local)
    off = 0
    for src in range(world):
        for ri, r in enumerate(reqs):
            if not r.multi:
                continue
            sl = r.slices
            if r.owner == src and sl[0].rank == rank:
                out[lw[(ri, 0)]] = recv[off : off + row].view(width, channels)
                off += row
            for p in range(len(sl) - 1):
                if sl[p].rank == src and sl[p + 1].rank == rank:
                    out[lw[(ri, p + 1)]] = recv[off : off + row].view(width, channels)
                    off += row
    return out  # type: ignore[return-value]


def kv_allgather(
    rows: torch.Tensor,  # [n_r, B] this slice's KV rows (one DSA layer, any byte layout)
    counts: list[int],  # slice token counts in slice order
    group: dist.ProcessGroup | None,
) -> torch.Tensor:
    """All slices' new KV rows of one DSA layer, concatenated in token order, on every
    rank of the CP group (helpers attend to earlier slices; the owner stores them)."""
    if len(counts) == 1:
        return rows
    m = max(counts)
    pad = torch.zeros((m,) + tuple(rows.shape[1:]), dtype=rows.dtype, device=rows.device)
    pad[: rows.shape[0]].copy_(rows)
    allr = torch.empty((len(counts),) + tuple(pad.shape), dtype=rows.dtype, device=rows.device)
    dist.all_gather_into_tensor(allr.view(-1), pad.view(-1), group=group)
    return torch.cat([allr[i, :c] for i, c in enumerate(counts)], 0)


# --- engine integration (PFCP4): the step context the model runner sets ------


@dataclass
class PfcpWork:
    """One of this rank's slices of a multi-slice pooled request in this step."""

    req: int  # plan index
    idx: int  # slice index (the owner's is the last)
    lo: int  # token rows [lo, hi) of the step's batch
    hi: int
    seq: int  # batch row (sequence index of the KDA / DSA metadata)


@dataclass
class PfcpStep:
    """Per-step PFCP context (model runner -> KDA / DSA layers). Every DP rank of
    the group has one in a collective step (``plan.active``), also a rank that
    runs only the dummy batch (``works`` empty): each KDA layer runs one halo
    all_to_all + the two scan all_to_alls, each DSA layer one all_gather."""

    plan: object  # pf_cp_plan.CpStepPlan
    group: dist.ProcessGroup | None
    works: list[PfcpWork]
    # KDA layer name -> {plan index: state slot holding the request's state at
    # ctx (the owner's block (ctx-1)//bs), -1 when ctx == 0} for owned requests
    x0_slots: dict[str, dict[int, int]]
    # DSA: rows this rank inserts from other ranks' slices: index into the
    # gathered [world * max_send, C] rows, and the slot mapping per layer name
    dsa_recv_index: torch.Tensor | None
    dsa_slots: dict[str, torch.Tensor]
    dsa_max_send: int  # rows per rank in the gather (padded)
    # this rank's non-last slices' token rows [lo, hi), in plan order
    dsa_send_rows: list[tuple[int, int]]
    stats: dict = None  # type: ignore[assignment]
    # PFCP6: engineered exchange ops (ops/pf_cp_xk.py), built by PfcpRunner
    xs: object = None  # pf_cp_xk.XkStep (None: prototype path)
    symm: object = None  # pf_cp_xk.XkSymm (None: NCCL a2a)
    ship: object = None  # pf_cp_xk.CtxShipper (context KV broadcast prefetch)
    # KDA layer name -> device x0 slot table override (KV groups whose owner
    # slots differ from the one XkStep was built with)
    xk_x0slot: dict = field(default_factory=dict)
    ablate: frozenset = frozenset()


# PFCP6 knobs (read per step by PfcpRunner.begin):
#   PFCP_XK       symm (default) | nccl | off (prototype exchange)
#   PFCP_DSA_ROWS proj (default: gather the sender's own [kv_lora | index_k]
#                 projection rows, 704 bf16/token, insert without re-projection)
#                 | hidden (PFCP4: gather the layer input rows, re-project)
#   PFCP_ABLATE   timing-only ablations (results WRONG), comma list of
#                 ids, ctx, halo, scan, dsa, dsains, conv (keep the fused
#                 conv+in_proj; implies halo)
# knobs() runs per DSA layer of every CP prefill step: its value is cached until
# os.environ is next written (``env_reads.generation``), so in-process A/B arms
# that set the variables still take effect, and each watched env read (frame walk
# of the CuTe cache's read recorder) is paid once, not 72x per step.
_KNOBS: list = [None, None]


def knobs() -> tuple[str, str, frozenset]:
    generation = env_reads.generation()
    if _KNOBS[0] == generation:
        return _KNOBS[1]
    _KNOBS[1] = _knobs()
    _KNOBS[0] = generation
    return _KNOBS[1]


def _knobs() -> tuple[str, str, frozenset]:
    xk = os.environ.get("PFCP_XK", "symm")
    rows = os.environ.get("PFCP_DSA_ROWS", "proj")
    raw = os.environ.get("PFCP_ABLATE", "").replace("+", ",")
    ab = frozenset(x for x in raw.split(",") if x)
    if "conv" in ab:
        ab = ab | {"halo"}
    return xk, rows, ab


STEP: PfcpStep | None = None
_SCAN_BUFS: dict = {}
# Tests (PFCP_DEBUG=1): layer name -> [(slice index, halo [width, C], X_p)] of
# this rank's works in the last CP step.
DEBUG: dict | None = {} if __import__("os").environ.get("PFCP_DEBUG") == "1" else None


def active() -> bool:
    return STEP is not None


def _scan_bufs(heads: int, world: int, max_local: int, max_slices: int, device):
    key = (heads, world, str(device))
    b = _SCAN_BUFS.get(key)
    if b is None or b.max_local < max_local or b.max_slices < max_slices:
        b = CpScanBuffers(
            heads, world, max(max_local, 1), max(max_slices, world), device
        )
        _SCAN_BUFS[key] = b
    return b


def send_plan(plan) -> list[list[tuple[int, int, int]]]:
    """Per source rank: (plan index, slice index, offset) of the non-last slices
    of multi-slice requests it sends in the DSA gather (plan order)."""
    out: list[list[tuple[int, int, int]]] = [[] for _ in range(plan.world)]
    off = [0] * plan.world
    for ri, r in enumerate(plan.reqs):
        if not r.multi:
            continue
        for p, s in enumerate(r.slices[:-1]):
            out[s.rank].append((ri, p, off[s.rank]))
            off[s.rank] += s.tokens
    return out


def kda_layer_cp(
    layer,
    *,
    conv_state: torch.Tensor | None,  # [slots, C, width-1] (dim-first view)
    recurrent_state: torch.Tensor | None,  # [slots, H, D, D]
    mixed_qkv: torch.Tensor | None,  # [T, C] raw (pre-conv) q|k|v rows
    state_indices: torch.Tensor | None,  # [num_seqs] this step's state slots
    phase: str,
    q: torch.Tensor | None = None,  # [1, T, H, D] conv outputs (phase "scan")
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    g: torch.Tensor | None = None,  # [1, T, H, D] raw gate
    beta: torch.Tensor | None = None,  # [1, T, H]
    workspace: torch.Tensor | None = None,
) -> None:
    """One KDA layer of a PFCP step ("stock path with corrected slots").

    phase "halo" (before the stock conv): each local slice's short-conv state
    (the previous slice's last width-1 pre-conv rows; slice 0: the owner's conv
    state at ctx) arrives by one all_to_all and is written into the slice's conv
    slot. phase "scan" (after the conv, before the stock KDA kernel): helper
    slices compute their (M_p, C_p) transitions, the head-sharded scan gives every
    slice its initial state X_p, written (fp32) into the slice's state slot. The
    stock prefill then runs each slice as a chunk that resumes from its slot:
    equivalent to a chunk boundary at every slice start. A rank without local
    slices calls both phases with no tensors (the collectives are group-wide).
    """
    st = STEP
    assert st is not None
    if phase in st.ablate:
        return
    if st.xs is not None:
        torch.cuda.nvtx.range_push(f"pfcp.{phase}")
        _kda_layer_xk(
            st, layer, conv_state, recurrent_state, mixed_qkv, state_indices,
            phase, q, k, v, g, beta, workspace,
        )  # fmt: skip
        torch.cuda.nvtx.range_pop()
        return
    plan = st.plan
    name = layer.prefix
    width = layer.conv_size - 1
    chans = 3 * layer.local_projection_size
    dev = torch.device("cuda", torch.cuda.current_device())
    works = st.works
    if phase == "halo":
        cdt = conv_state.dtype if conv_state is not None else torch.bfloat16
        tails = []
        for w in works:
            assert mixed_qkv is not None and w.hi - w.lo >= width
            tails.append(mixed_qkv[w.hi - width : w.hi].to(cdt))
        halo0 = {}
        x0 = st.x0_slots.get(name, {})
        for ri, r in enumerate(plan.reqs):
            if r.multi and r.owner == plan.rank:
                slot = x0.get(ri, -1)
                if slot >= 0:
                    assert conv_state is not None
                    halo0[ri] = conv_state[slot].t().contiguous()  # [width, C]
                else:
                    halo0[ri] = torch.zeros((width, chans), dtype=cdt, device=dev)
        halos = conv_halo_a2a(
            plan=_LocalPlan(plan, works),
            tails=tails,
            halo0=halo0,
            width=width,
            channels=chans,
            dtype=cdt,
            device=dev,
            group=st.group,
        )
        if DEBUG is not None:
            DEBUG[name] = [(w.idx, h.clone(), None) for w, h in zip(works, halos)]
        for w, h in zip(works, halos):
            assert conv_state is not None and state_indices is not None
            conv_state[state_indices[w.seq : w.seq + 1].long()] = h.t().unsqueeze(0).to(
                conv_state.dtype
            )
        return
    assert phase == "scan"
    H = layer.local_num_heads
    cw = []
    xinit = {}
    x0 = st.x0_slots.get(name, {})
    for ri, r in enumerate(plan.reqs):
        if r.multi and r.owner == plan.rank:
            slot = x0.get(ri, -1)
            if slot >= 0:
                assert recurrent_state is not None
                xinit[ri] = recurrent_state[slot : slot + 1]
            else:
                xinit[ri] = torch.zeros((1, H, 128, 128), dtype=torch.float32, device=dev)
    scratch = None
    for w in works:
        last = w.idx == len(plan.reqs[w.req].slices) - 1
        n = w.hi - w.lo
        if not last:
            sl = slice(w.lo, w.hi)
            if scratch is None or scratch.shape[1] < n:
                scratch = torch.empty((1, n, H, 128), dtype=q.dtype, device=dev)
            cw.append(
                CpKdaWork(
                    w.req, w.idx,
                    q[:, sl].contiguous(), k[:, sl].contiguous(),
                    v[:, sl].contiguous(), g[:, sl].contiguous(),
                    beta[:, sl].contiguous(), scratch[:, :n],
                )
            )  # fmt: skip
        else:
            dummy = torch.empty((1, 0, H, 128), dtype=torch.bfloat16, device=dev)
            cw.append(
                CpKdaWork(
                    w.req, w.idx, dummy, dummy, dummy, dummy,
                    torch.empty((1, 0, H), dtype=torch.bfloat16, device=dev), dummy,
                    initial_state=xinit[w.req],
                )
            )  # fmt: skip
    nslices = sum(len(r.slices) for r in plan.reqs if r.multi)
    bufs = _scan_bufs(H, plan.world, len(works), nslices, dev)
    if workspace is None:
        workspace = torch.empty(0, dtype=torch.uint8, device=dev)
    X = kda_cp_layer(
        plan=plan,
        works=cw,
        A_log=layer.A_log,
        dt_bias=layer.dt_bias,
        lower_bound=layer.gate_lower_bound,
        bufs=bufs,
        workspace=workspace,
        group=st.group,
        run_output=False,
    )
    if DEBUG is not None and name in DEBUG:
        DEBUG[name] = [(i, h, x.clone()) for (i, h, _), x in zip(DEBUG[name], X)]
    for w, x in zip(works, X):
        assert recurrent_state is not None and state_indices is not None
        recurrent_state[state_indices[w.seq : w.seq + 1].long()] = x.to(recurrent_state.dtype)


_XK_SCRATCH: dict = {}


def _kda_layer_xk(
    st, layer, conv_state, recurrent_state, mixed_qkv, state_indices, phase,
    q, k, v, g, beta, workspace,
) -> None:  # fmt: skip
    """kda_layer_cp on the engineered ops (pf_cp_xk): device copy tables built
    once per step, symmetric-memory one-shot puts, no per-layer host work beyond
    the launches. Bitwise the prototype (pf_cp_xk docstring)."""
    from vllm.models.kimi_k3.nvidia.ops import pf_cp_xk as XK

    xs = st.xs
    works = st.works
    name = layer.prefix
    ov = st.xk_x0slot.get(name)
    saved = None
    if ov is not None:
        saved, xs.x0slot = xs.x0slot, ov
    try:
        slots = None
        if works:
            assert state_indices is not None
            slots = xs.slots_tensor(state_indices, [w.seq for w in works])
        if phase == "halo":
            XK.conv_halo_xk(
                xs,
                mixed_qkv=mixed_qkv if works else None,
                conv_state=conv_state if works else None,
                slots=slots,
                group=st.group,
                symm=st.symm,
            )
            return
        assert phase == "scan"
        xw = []
        if works:
            H = layer.local_num_heads
            nmax = max(w.hi - w.lo for w in works)
            key = (H, q.dtype, str(q.device))
            sc = _XK_SCRATCH.get(key)
            if sc is None or sc.shape[1] < nmax:
                sc = torch.empty((1, nmax, H, 128), dtype=q.dtype, device=q.device)
                _XK_SCRATCH[key] = sc
            for w in works:
                if w.idx == len(st.plan.reqs[w.req].slices) - 1:
                    xw.append(XK.XkKdaWork())
                    continue
                sl = slice(w.lo, w.hi)
                xw.append(
                    XK.XkKdaWork(
                        q[:, sl].contiguous(), k[:, sl].contiguous(),
                        v[:, sl].contiguous(), g[:, sl].contiguous(),
                        beta[:, sl].contiguous(), out=sc[:, : w.hi - w.lo],
                    )
                )  # fmt: skip
        if workspace is None:
            workspace = torch.empty(0, dtype=torch.uint8, device=xs.dev)
        XK.kda_cp_scan(
            xs,
            xw,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            lower_bound=layer.gate_lower_bound,
            workspace=workspace,
            x0_state=recurrent_state if works else None,
            out_state=recurrent_state if works else None,
            out_slots=slots,
            group=st.group,
            symm=st.symm,
        )
    finally:
        if saved is not None:
            xs.x0slot = saved


class _LocalPlan:
    """plan.local() restricted to the multi-slice works (conv_halo_a2a indexes
    its ``tails`` by plan.local() position)."""

    def __init__(self, plan, works):
        self._plan = plan
        self._local = [(w.req, w.idx) for w in works]
        self.rank, self.world, self.reqs = plan.rank, plan.world, plan.reqs

    def local(self):
        return self._local


def dsa_gather_insert(
    *,
    parts: list[torch.Tensor],  # [T, c_i] row blocks of this rank's tokens
    insert,  # callable(rows [n, sum c_i], mla_slots, index_slots) or None
    mla_layer: str,
    index_layer: str,
) -> None:
    """DSA layer of a PFCP step: all_gather the rows (``parts`` concatenated) of
    every helper slice and insert the rows this rank needs (owner: every helper
    slice; helper p: the slices before p) into its caches with this rank's slot
    mappings. Fused DSA forward: the pre-norm [kv_c | k_pe | index_k] rows and the
    same prologue kernel (bitwise the owner's rows). Unfused forward: the layer
    input rows, projected and inserted by the stock ops. Every rank of the group
    calls it (dummy ranks with ``insert`` None still contribute)."""
    st = STEP
    assert st is not None
    if "dsa" in st.ablate:
        return
    if st.ship is not None:
        st.ship.wait(mla_layer)
        st.ship.wait(index_layer)
    if st.xs is not None:
        from vllm.models.kimi_k3.nvidia.ops import pf_cp_xk as XK

        torch.cuda.nvtx.range_push("pfcp.dsa")
        rows = XK.dsa_gather_xk(st.xs, parts, st.dsa_recv_index, st.group)
        if rows is not None and insert is not None and "dsains" not in st.ablate:
            insert(rows, st.dsa_slots[mla_layer], st.dsa_slots[index_layer])
        torch.cuda.nvtx.range_pop()
        return
    C = sum(p.shape[-1] for p in parts)
    m = st.dsa_max_send
    if m == 0:
        return
    dev, dt = parts[0].device, parts[0].dtype
    send = torch.zeros((m, C), dtype=dt, device=dev)
    off = 0
    for lo, hi in st.dsa_send_rows:
        n = hi - lo
        send[off : off + n] = torch.cat([p[lo:hi] for p in parts], -1)
        off += n
    allr = torch.empty((st.plan.world * m, C), dtype=dt, device=dev)
    dist.all_gather_into_tensor(allr, send, group=st.group)
    if st.dsa_recv_index is None or insert is None or "dsains" in st.ablate:
        return
    rows = allr.index_select(0, st.dsa_recv_index)
    insert(rows, st.dsa_slots[mla_layer], st.dsa_slots[index_layer])
