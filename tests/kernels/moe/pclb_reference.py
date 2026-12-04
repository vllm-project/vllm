# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU reference implementations of the PCLB kernels.

Pure PyTorch ports of the device code behind ``torch.ops._moe_C.pclb_*``: the
home-table route, the tensor-parallel decode router (``route_tp_decode``), the
tensor-parallel Weyl router, the data-parallel router's quotas and exact
route, and the end-of-step planner with its pull plan. They take CPU tensors
and need no GPU; the GPU tests compare the ops against them. The decode
planner has no reference; its tests check properties of its output instead.

Integer results are exact. Three float operations of the kernels are
emulated:

- ``__fdividef`` in the router thresholds is evaluated as ``a * (1 / b)`` in
  float32 with a correctly rounded reciprocal. The hardware reciprocal is
  within one ulp of it, which can move a truncated threshold by one.
- ``rsqrtf`` in the planner's histogram cosine is ``torch.rsqrt``. Only the
  forecast decay and the cosine-scaled swap cost depend on it; with an empty
  forecast, or with ``ema_decay=0`` and ``swap_cost <= swap_cost_floor``, the
  planner is exact.
- Multiply-adds that nvcc contracts into FMAs are rounded once, as on the GPU.

The kernels truncate int64 expert ids to 32 bits, so ids must fit in int32.
"""

from dataclasses import dataclass
from typing import Final, NamedTuple

import torch

REPLICA_SLOTS_PER_RANK: Final = 2  # default replica slots per rank (K)
ALT_BITS: Final = 10
THR_ONE: Final = 1 << 17
EPOCH_MASK: Final = 0x7FFFFFFF
TP_MIN_MOVE: Final = 16
TP_ITERS: Final = 6
DP_ITERS: Final = 4  # kWaterFillIters in router_dp.cu
PLAN_ITERS: Final = 16
PLAN_MAX_SWAPS: Final = 4
PLAN_MAX_FANOUT: Final = 2
MAX_PULL_TASKS: Final = 256

_U32: Final = 0xFFFFFFFF
_U64: Final = 0xFFFFFFFFFFFFFFFF
_INT64_MAX: Final = 2**63 - 1
_WEYL_POS: Final = 0x9E3779B1
_WEYL_EXPERT: Final = 0x85EBCA6B
_TINY: Final = 1e-6
_BLOCK: Final = 256
_WARP: Final = 32
_KEY_G_MAX: Final = 65535


@dataclass(frozen=True)
class Topology:
    """PCLB expert-slot layout.

    EP rank ``r`` holds home experts ``r * EH .. r * EH + EH - 1`` in physical
    slots ``r * LP .. r * LP + EH - 1``, followed by ``K`` replica slots, with
    ``EH = E / R`` and ``LP = EH + K``. Replica ``q = K * r + k`` is slot
    ``k`` of rank ``r``.

    Attributes:
        ep_size: Number of EP ranks (R).
        num_experts: Number of logical routed experts (E).
        replica_slots_per_rank: Replica slots per rank (K), 1 or 2.

    """

    ep_size: int
    num_experts: int
    replica_slots_per_rank: int = REPLICA_SLOTS_PER_RANK

    @classmethod
    def from_physical(
        cls,
        num_physical: int,
        ep_size: int,
        replica_slots_per_rank: int = REPLICA_SLOTS_PER_RANK,
    ) -> "Topology":
        """Return the topology of a ``[num_physical]`` slot row."""
        return cls(
            ep_size,
            num_physical - replica_slots_per_rank * ep_size,
            replica_slots_per_rank,
        )

    @property
    def experts_per_rank(self) -> int:
        return self.num_experts // self.ep_size

    @property
    def physical_slots_per_rank(self) -> int:
        return self.experts_per_rank + self.replica_slots_per_rank

    @property
    def num_physical(self) -> int:
        return self.ep_size * self.physical_slots_per_rank

    @property
    def num_replica_slots(self) -> int:
        return self.ep_size * self.replica_slots_per_rank

    def replica_rank(self, replica: int) -> int:
        """Return the rank that holds replica ``replica``."""
        return replica // self.replica_slots_per_rank

    def home_slot(self, expert: int) -> int:
        rank, k = divmod(expert, self.experts_per_rank)
        return rank * self.physical_slots_per_rank + k

    def replica_slot(self, replica: int) -> int:
        """Return the physical slot of replica ``replica``."""
        rank, k = divmod(replica, self.replica_slots_per_rank)
        return rank * self.physical_slots_per_rank + self.experts_per_rank + k

    def home_slots(self) -> torch.Tensor:
        """Return the int64 ``[E]`` home slot of every expert."""
        experts = torch.arange(self.num_experts)
        eh = self.experts_per_rank
        return experts // eh * self.physical_slots_per_rank + experts % eh


def home_slot_map(
    num_experts: int,
    ep_size: int,
    replica_slots_per_rank: int = REPLICA_SLOTS_PER_RANK,
) -> torch.Tensor:
    """Return the int32 ``home_map`` of ``pclb_route_home``."""
    topo = Topology(ep_size, num_experts, replica_slots_per_rank)
    return topo.home_slots().to(torch.int32)


def initial_cur_all(
    num_experts: int,
    ep_size: int,
    replica_slots_per_rank: int = REPLICA_SLOTS_PER_RANK,
) -> torch.Tensor:
    """Return the initial int32 ``cur_all`` row: idle copies of every rank's
    first ``replica_slots_per_rank`` home experts."""
    eh = num_experts // ep_size
    k_slots = replica_slots_per_rank
    replicas = torch.arange(ep_size * k_slots)
    residents = replicas // k_slots * eh + replicas % k_slots
    return residents.to(torch.int32)


def home_count_rows(
    hist: torch.Tensor,
    ep_size: int,
    replica_slots_per_rank: int = REPLICA_SLOTS_PER_RANK,
) -> torch.Tensor:
    """Scatter ``[..., E]`` expert histograms to int32 ``[..., P]`` count rows.

    The routers accumulate each expert's tokens at its home slot, which is
    where the planner reads them; replica slots stay zero.
    """
    topo = Topology(ep_size, hist.shape[-1], replica_slots_per_rank)
    cnt = torch.zeros(*hist.shape[:-1], topo.num_physical, dtype=torch.int32)
    cnt[..., topo.home_slots()] = hist.to(torch.int32)
    return cnt


def dir_entry(epoch: int, expert: int) -> int:
    """Return the directory word ``(epoch << 32) | expert`` as a signed int64."""
    word = ((epoch & EPOCH_MASK) << 32) | (expert & _U32)
    return word - (1 << 64) if word >= 1 << 63 else word


def board_directory(
    board_words: torch.Tensor,
    dir_offset: int,
    num_layers: int,
    replica_slots_per_rank: int = REPLICA_SLOTS_PER_RANK,
) -> torch.Tensor:
    """View the replica directory of PCLB boards as the kernels address it.

    Args:
        board_words: int32 ``[..., num_words]`` boards.
        dir_offset: Word offset of the directory (``BoardLayout.dir_offset``).
        num_layers: Number of MoE layers.
        replica_slots_per_rank: Replica slots per rank (K).

    Returns:
        An int64 ``[..., 2, num_layers, K]`` view: per epoch parity and layer,
        the directory words of the board owner's replica slots.

    """
    num_words = 2 * num_layers * replica_slots_per_rank * 2
    words = board_words[..., dir_offset : dir_offset + num_words]
    return words.view(torch.int64).unflatten(
        -1, (2, num_layers, replica_slots_per_rank)
    )


def _mul_u32(a: torch.Tensor, b: int) -> torch.Tensor:
    """Return ``(a * b) mod 2**32`` for int64 ``a`` in ``[0, 2**32)``
    without int64 overflow."""
    lo = a & 0xFFFF
    hi = a >> 16
    return (lo * b + (((hi * b) & 0xFFFF) << 16)) & _U32


def approx_threshold(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """Return ``uint32(__fdividef(float(num) * 2**17, float(den)))``.

    Args:
        num: Moved tokens.
        den: Tokens of the expert, positive.

    Returns:
        The truncated int64 thresholds. See the module docstring for the
        one-ulp caveat.

    """
    scaled = num.to(torch.float32) * float(THR_ONE)
    return (scaled * torch.reciprocal(den.to(torch.float32))).to(torch.int64)


def fma_f32(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Return the float32 ``a * b + c`` rounded once.

    The product of two float32 values is exact in float64, so only the
    float64 sum is inexact. Its error is recovered exactly (TwoSum) and
    decides the float32 rounding when the float64 sum lands on a float32 tie.
    """
    a64, b64, c64 = a.double(), b.double(), c.double()
    prod = a64 * b64
    total = prod + c64
    back = total - prod
    err = (prod - (total - back)) + (c64 - back)
    rounded = total.float()
    rounded64 = rounded.double()
    toward = torch.where(
        total > rounded64,
        torch.full_like(rounded, float("inf")),
        torch.full_like(rounded, float("-inf")),
    )
    other = torch.nextafter(rounded, toward)
    tie = (total != rounded64) & (total == (rounded64 + other.double()) * 0.5)
    fixed = torch.where(
        err > 0, torch.maximum(rounded, other), torch.minimum(rounded, other)
    )
    return torch.where(tie & (err != 0), fixed, rounded)


def _flat_ids(topk_ids: torch.Tensor) -> torch.Tensor:
    if topk_ids.dtype not in (torch.int32, torch.int64) or topk_ids.dim() != 2:
        raise ValueError("topk_ids must be an int32 or int64 [N, K] tensor.")
    flat = topk_ids.reshape(-1).to(torch.int64)
    if flat.numel() and (flat.min() < -(2**31) or flat.max() >= 2**31):
        raise ValueError("The PCLB kernels truncate expert ids to int32.")
    return flat


def _home_of(
    flat: torch.Tensor, topo: Topology
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    valid = (flat >= 0) & (flat < topo.num_experts)
    expert = flat.clamp(0, topo.num_experts - 1)
    eh = topo.experts_per_rank
    home = expert // eh * topo.physical_slots_per_rank + expert % eh
    return valid, expert, home


def expert_histogram(topk_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Return the int64 ``[E]`` count of the ids in ``[0, E)``."""
    flat = _flat_ids(topk_ids)
    valid = flat[(flat >= 0) & (flat < num_experts)]
    return torch.bincount(valid, minlength=num_experts)


def _add_home_counts(
    cnt_row: torch.Tensor, counts: torch.Tensor, topo: Topology
) -> torch.Tensor:
    new_cnt = cnt_row.to(torch.int64).clone()
    new_cnt[topo.home_slots()] += counts
    return new_cnt.to(torch.int32)


def route_home(topk_ids: torch.Tensor, home_map: torch.Tensor) -> torch.Tensor:
    """Reference of ``pclb_route_home``.

    Args:
        topk_ids: int32 or int64 ``[N, K]`` logical expert ids.
        home_map: int32 ``[E]`` slot of each expert.

    Returns:
        The routed ids; ids outside ``[0, E)`` are unchanged.

    """
    flat = _flat_ids(topk_ids)
    num_experts = home_map.numel()
    valid = (flat >= 0) & (flat < num_experts)
    mapped = home_map.to(torch.int64)[flat.clamp(0, num_experts - 1)]
    out = torch.where(valid, mapped, flat)
    return out.to(topk_ids.dtype).view_as(topk_ids)


def route_tp_decode(
    topk_ids: torch.Tensor,
    cur_all_row: torch.Tensor,
    cnt_row: torch.Tensor,
    active_weight: int,
    *,
    replica_slots_per_rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference of ``pclb_route_tp_decode``.

    A rank's load is the sum of ``h + active_weight`` over its home experts
    with ``h > 0`` tokens. Each expert with tokens and a replica on another
    rank (its first such replica) is a candidate move costing
    ``h + active_weight``. Up to 16 times, the move (or the undo of a made
    move) with the largest gain ``min(cost, diff - cost)`` over
    ``diff = load(src) - load(dst) > cost`` is applied, the first on ties.
    Moved experts route to their replica, the others home; every id is
    counted at its home slot.

    Returns:
        The routed ids and the updated counts.

    """
    num_replicas = cur_all_row.numel()
    ep_size = num_replicas // replica_slots_per_rank
    topo = Topology.from_physical(cnt_row.numel(), ep_size, replica_slots_per_rank)
    eh = topo.experts_per_rank
    flat = _flat_ids(topk_ids)
    valid, expert, _ = _home_of(flat, topo)
    hist = torch.bincount(expert[valid], minlength=topo.num_experts).tolist()
    w = max(active_weight, 0)
    load = [
        sum(h + w for h in hist[r * eh : (r + 1) * eh] if h > 0) for r in range(ep_size)
    ]
    edges: list[tuple[int, int, int, int, int]] = []
    for q, e in enumerate(cur_all_row.tolist()):
        dst = topo.replica_rank(q)
        if not 0 <= e < topo.num_experts or e // eh == dst or hist[e] <= 0:
            continue
        if any(edge[0] == e for edge in edges):
            continue
        edges.append((e, e // eh, dst, topo.replica_slot(q), hist[e] + w))
    moved = [False] * len(edges)
    for _ in range(min(len(edges), 16)):
        best, best_gain = -1, 0
        for i, (_, home, dst, _, cost) in enumerate(edges):
            src, to = (dst, home) if moved[i] else (home, dst)
            diff = load[src] - load[to]
            if diff > cost and min(cost, diff - cost) > best_gain:
                best, best_gain = i, min(cost, diff - cost)
        if best < 0:
            break
        _, home, dst, _, cost = edges[best]
        src, to = (dst, home) if moved[best] else (home, dst)
        load[src] -= cost
        load[to] += cost
        moved[best] = not moved[best]
    slots = topo.home_slots()
    for (e, _, _, replica_slot, _), is_moved in zip(edges, moved):
        if is_moved:
            slots[e] = replica_slot
    out = torch.where(valid, slots[expert], flat)
    new_cnt = _add_home_counts(cnt_row, torch.tensor(hist), topo)
    return out.to(topk_ids.dtype).view_as(topk_ids), new_cnt


def _ceil_tiles(h: int, bm: int) -> int:
    return 0 if h <= 0 else (h + bm - 1) // bm


def _floor_to_tile(a: int, bm: int) -> int:
    if a <= 0:
        return 0
    return a if bm <= 1 else a // bm * bm


def _first_valid_replicas(cur: list[int], topo: Topology) -> list[bool]:
    """Replicas holding an expert homed on another rank; for an expert held
    twice, only the first."""
    eh, num_experts = topo.experts_per_rank, topo.num_experts
    ok = [
        0 <= e < num_experts and e // eh != topo.replica_rank(q)
        for q, e in enumerate(cur)
    ]
    return [
        ok[q] and not any(ok[p] and cur[p] == cur[q] for p in range(q))
        for q in range(len(cur))
    ]


def tp_replica_table(
    hist: torch.Tensor,
    cur_all_row: torch.Tensor,
    *,
    block_m: int,
    mtile: bool,
    min_quota: int = TP_MIN_MOVE,
    iters: int = TP_ITERS,
    replica_slots_per_rank: int,
) -> torch.Tensor:
    """Return the replica table the TP router writes to ``workspace[:K*R]``.

    Entry ``q`` is ``(threshold << 10) | slot`` when replica ``q`` takes
    tokens, else 0; ``slot`` is the replica's physical slot and a threshold of
    ``2**17`` moves every token of the expert.

    Args:
        hist: ``[E]`` token count of each expert in the layer.
        cur_all_row: ``[K*R]`` expert of each replica.
        block_m: Token granularity of the moves.
        mtile: Balance ``block_m`` tiles instead of tokens.
        min_quota: Smallest move, in tokens.
        iters: Water-fill sweeps; the kernel runs at most 8.
        replica_slots_per_rank: Replica slots per rank (K).

    """
    nrep = cur_all_row.numel()
    k_slots = replica_slots_per_rank
    topo = Topology(nrep // k_slots, hist.numel(), k_slots)
    eh = topo.experts_per_rank
    h = [int(v) for v in hist.tolist()]
    cur = [int(v) for v in cur_all_row.tolist()]
    bm = max(block_m, 1)
    tiles = mtile and bm > 1

    def cost(v: int) -> int:
        return _ceil_tiles(v, bm) if tiles else v

    load = [sum(cost(h[r * eh + o]) for o in range(eh)) for r in range(topo.ep_size)]
    ok = _first_valid_replicas(cur, topo)
    hq = [h[cur[q]] if ok[q] else 0 for q in range(nrep)]
    gq = [cost(hq[q]) if hq[q] > 0 else 0 for q in range(nrep)]
    xq = [0] * nrep
    active = [q for q in range(nrep) if ok[q] and gq[q] > 0]
    for _ in range(min(iters, 8) if active else 0):
        changed = False
        for q in active:
            src, dst = cur[q] // eh, topo.replica_rank(q)
            nx = min(max(xq[q] + ((load[src] - load[dst]) >> 1), 0), gq[q])
            if nx != xq[q]:
                load[src] -= nx - xq[q]
                load[dst] += nx - xq[q]
                xq[q] = nx
                changed = True
        if not changed:
            break

    table = [0] * nrep
    partial: list[tuple[int, int, int]] = []
    for q in range(nrep):
        if not (ok[q] and xq[q] > 0 and hq[q] > 0):
            continue
        if tiles:
            mv = hq[q] if xq[q] >= gq[q] else xq[q] * bm
        else:
            mv = _floor_to_tile(xq[q], bm)
        mv = min(mv, hq[q])
        if mv < min_quota:
            continue
        table[q] = topo.replica_slot(q)
        if mv >= hq[q]:
            table[q] |= THR_ONE << ALT_BITS
            continue
        mv_eff = max(mv - ((gq[q] * bm - hq[q]) >> 1), 1) if tiles else mv
        partial.append((q, mv_eff, hq[q]))
    if partial:
        thresholds = approx_threshold(
            torch.tensor([p[1] for p in partial]),
            torch.tensor([p[2] for p in partial]),
        ).clamp(max=THR_ONE - 1)
        for (q, _, _), thr in zip(partial, thresholds.tolist()):
            table[q] |= thr << ALT_BITS
    return torch.tensor(table, dtype=torch.int32)


def apply_tp_table(
    topk_ids: torch.Tensor,
    cur_all_row: torch.Tensor,
    table: torch.Tensor,
    num_experts: int,
    *,
    replica_slots_per_rank: int,
) -> torch.Tensor:
    """Route ids by a TP replica table, as the router's second pass does.

    The id of expert ``e`` at flat position ``i`` goes to the replica when
    ``(i * 0x9E3779B1 + e * 0x85EBCA6B) >> 15 < threshold`` (uint32); the
    result depends on the table only, not on the launch grid.

    Args:
        topk_ids: int32 or int64 ``[N, top_k]`` logical expert ids.
        cur_all_row: ``[K*R]`` expert of each replica.
        table: ``[K*R]`` replica table, from the kernel's workspace or
            :func:`tp_replica_table`.
        num_experts: Number of logical routed experts.
        replica_slots_per_rank: Replica slots per rank (K).

    Returns:
        The routed ids.

    """
    k_slots = replica_slots_per_rank
    topo = Topology(cur_all_row.numel() // k_slots, num_experts, k_slots)
    by_expert = torch.zeros(num_experts, dtype=torch.int64)
    for expert, entry in zip(cur_all_row.tolist(), table.tolist()):
        if entry != 0:
            by_expert[expert] = entry & _U32
    flat = _flat_ids(topk_ids)
    valid, expert, home = _home_of(flat, topo)
    entry = by_expert[expert]
    thr = entry >> ALT_BITS
    pos = torch.arange(flat.numel()) & _U32
    hashed = ((_mul_u32(pos, _WEYL_POS) + _mul_u32(expert, _WEYL_EXPERT)) & _U32) >> 15
    to_replica = (entry != 0) & ((thr >= THR_ONE) | (hashed < thr))
    out = torch.where(valid, torch.where(to_replica, entry & 1023, home), flat)
    return out.to(topk_ids.dtype).view_as(topk_ids)


class TpRoute(NamedTuple):
    """Result of :func:`route_tp`.

    Attributes:
        ids: Routed ids.
        cnt_row: Updated counts.
        table: Replica table written to the workspace, or None when no
            replica holds an expert homed elsewhere and the table is left
            untouched.

    """

    ids: torch.Tensor
    cnt_row: torch.Tensor
    table: torch.Tensor | None


def route_tp(
    topk_ids: torch.Tensor,
    cur_all_row: torch.Tensor,
    cnt_row: torch.Tensor,
    *,
    block_m: int,
    mtile: bool,
    replica_slots_per_rank: int,
) -> TpRoute:
    """Reference of ``pclb_route_tp``.

    Args:
        topk_ids: int32 or int64 ``[N, top_k]`` logical expert ids.
        cur_all_row: int32 ``[K*R]`` expert of each replica.
        cnt_row: int32 ``[P]`` counts; the layer histogram is added at the
            home slots.
        block_m: Token granularity of the moves.
        mtile: Balance ``block_m`` tiles instead of tokens.
        replica_slots_per_rank: Replica slots per rank (K).

    """
    k_slots = replica_slots_per_rank
    ep_size = cur_all_row.numel() // k_slots
    topo = Topology.from_physical(cnt_row.numel(), ep_size, k_slots)
    if topk_ids.numel() == 0:
        return TpRoute(topk_ids.clone(), cnt_row.clone(), None)
    hist = expert_histogram(topk_ids, topo.num_experts)
    new_cnt = _add_home_counts(cnt_row, hist, topo)
    eh = topo.experts_per_rank
    has_replica = any(
        0 <= e < topo.num_experts and e // eh != topo.replica_rank(q)
        for q, e in enumerate(cur_all_row.tolist())
    )
    if not has_replica:
        ids = route_home(topk_ids, home_slot_map(topo.num_experts, ep_size, k_slots))
        return TpRoute(ids, new_cnt, None)
    table = tp_replica_table(
        hist, cur_all_row, block_m=block_m, mtile=mtile, replica_slots_per_rank=k_slots
    )
    ids = apply_tp_table(
        topk_ids,
        cur_all_row,
        table,
        topo.num_experts,
        replica_slots_per_rank=k_slots,
    )
    return TpRoute(ids, new_cnt, table)


class DpSplit(NamedTuple):
    """One DP rank's split of a layer, from the global histogram.

    Attributes:
        split_row: int32 ``[P]`` split row, ``(thr << 10) | slot`` at the
            home slot of each moved expert.
        split_exact: int32 ``[E]`` ``((q + 1) << 10) | slot`` for every expert
            this rank moves, ``q`` indexing the valid replica list.
        local_moves: int64 ``[E]`` tokens this rank moves to the replica.
        global_moves: int64 ``[E]`` tokens all ranks move together.
        totals: int64 ``[E]`` global histogram.

    """

    split_row: torch.Tensor
    split_exact: torch.Tensor
    local_moves: torch.Tensor
    global_moves: torch.Tensor
    totals: torch.Tensor


def dp_layer_split(
    hists: torch.Tensor,
    dir_entries: torch.Tensor,
    *,
    rank: int,
    dir_epoch: int,
    block_m: int,
    min_quota: int,
    iters: int = DP_ITERS,
) -> DpSplit:
    """Reference of the DP router's global water-fill and per-rank quotas.

    A replica counts when its directory entry carries ``dir_epoch`` and an
    expert homed on another rank; for an expert held twice, the first entry
    in rank-major order wins. The water-fill sweeps the replicas in that
    order, updating the loads in place, at most ``iters`` times and until no
    quota moves by ``max(block_m // 2, 1)`` tokens or more. Rank ``r`` moves
    ``floor(pa * m / H) - floor(pb * m / H)`` tokens of an expert moved ``m``
    times in total, with ``pb`` and ``pa`` the expert's token counts summed
    over the ranks before ``r`` and up to ``r``, so the ranks move exactly
    ``m`` tokens together.

    Args:
        hists: ``[R, E]`` histogram of the layer on every rank.
        dir_entries: int64 ``[R, K]`` published directory word of every
            replica, see :func:`dir_entry`.
        rank: This rank.
        dir_epoch: Epoch a directory entry must carry.
        block_m: Token granularity of the moves.
        min_quota: Smallest global move, in tokens.
        iters: Most water-fill sweeps.

    """
    ep_size, num_experts = hists.shape
    k_slots = dir_entries.shape[1]
    topo = Topology(ep_size, num_experts, k_slots)
    eh = topo.experts_per_rank
    per_rank = hists.to(torch.int64)
    totals = per_rank.sum(0)
    before = per_rank[:rank].sum(0)
    own = per_rank[rank]
    tot = [int(v) for v in totals.tolist()]
    load = [sum(tot[r * eh : (r + 1) * eh]) for r in range(ep_size)]
    want_epoch = dir_epoch & EPOCH_MASK
    seen: set[int] = set()
    slots: list[list[int]] = []
    for r in range(ep_size):
        for k in range(k_slots):
            word = int(dir_entries[r, k]) & _U64
            expert = word & _U32
            if (
                (word >> 32) & EPOCH_MASK != want_epoch
                or expert >= num_experts
                or expert // eh == r
                or expert in seen
            ):
                continue
            seen.add(expert)
            q = r * k_slots + k
            slots.append(
                [expert, expert // eh, r, topo.replica_slot(q), tot[expert], 0]
            )
    stop_tol = block_m >> 1 if block_m > 1 else 1
    for _ in range(iters if slots else 0):
        max_move = 0
        for slot in slots:
            _, src, dst, _, total, x = slot
            nx = min(max(x + ((load[src] - load[dst]) >> 1), 0), total)
            load[src] -= nx - x
            load[dst] += nx - x
            slot[5] = nx
            max_move = max(max_move, abs(nx - x))
        if max_move < stop_tol:
            break

    split_row = torch.zeros(topo.num_physical, dtype=torch.int64)
    split_exact = torch.zeros(num_experts, dtype=torch.int64)
    local_moves = torch.zeros(num_experts, dtype=torch.int64)
    global_moves = torch.zeros(num_experts, dtype=torch.int64)
    bm = max(block_m, 1)
    min_quota = max(min_quota, 1)
    for q, (expert, src, _, alt, total, x) in enumerate(slots):
        moved = min(_floor_to_tile(x, bm), total)
        if moved < min_quota or total <= 0:
            continue
        pb = int(before[expert])
        pa = pb + int(own[expert])
        local = pa * moved // total - pb * moved // total
        if local > 0:
            split_exact[expert] = ((q + 1) << ALT_BITS) | alt
        if moved >= total:
            thr = THR_ONE
        else:
            thr = int(approx_threshold(torch.tensor(moved), torch.tensor(total)))
            thr = min(thr, THR_ONE)
        split_row[topo.home_slot(expert)] = (thr << ALT_BITS) | alt
        local_moves[expert] = local
        global_moves[expert] = moved
    return DpSplit(
        split_row.to(torch.int32),
        split_exact.to(torch.int32),
        local_moves,
        global_moves,
        totals,
    )


def apply_dp_split(
    topk_ids: torch.Tensor, split: DpSplit, ep_size: int
) -> torch.Tensor:
    """Route ids as the DP exact-route kernel does: the first
    ``local_moves[e]`` ids of each moved expert ``e``, in flat order, go to
    its replica and every other id goes home."""
    num_experts = split.split_exact.numel()
    k_slots = (split.split_row.numel() - num_experts) // ep_size
    topo = Topology(ep_size, num_experts, k_slots)
    flat = _flat_ids(topk_ids)
    valid, expert, home = _home_of(flat, topo)
    occurrence = torch.full_like(flat, _INT64_MAX)
    idx = valid.nonzero().squeeze(1)
    experts = expert[idx]
    order = torch.sort(experts, stable=True).indices
    counts = torch.bincount(experts, minlength=num_experts)
    starts = torch.cumsum(counts, 0) - counts
    rank_sorted = torch.arange(idx.numel()) - starts[experts[order]]
    occurrence[idx[order]] = rank_sorted
    entry = split.split_exact.to(torch.int64)[expert]
    to_replica = (entry != 0) & (occurrence < split.local_moves[expert])
    out = torch.where(valid, torch.where(to_replica, entry & 1023, home), flat)
    return out.to(topk_ids.dtype).view_as(topk_ids)


class DpRoute(NamedTuple):
    """Result of :func:`route_dp`.

    Attributes:
        ids: Routed ids.
        cnt_row: Updated counts: the global histogram at the home slots, or
            zeros there after a timeout.
        split_row: Split row of the layer.
        split_exact: Exact split written to ``workspace[:E]``.
        local_hist: This rank's histogram, published on its board.
        split: The full split, or None after a timeout.

    """

    ids: torch.Tensor
    cnt_row: torch.Tensor
    split_row: torch.Tensor
    split_exact: torch.Tensor
    local_hist: torch.Tensor
    split: DpSplit | None


def route_dp(
    topk_ids: torch.Tensor,
    hists: torch.Tensor,
    dir_entries: torch.Tensor,
    cnt_row: torch.Tensor,
    *,
    rank: int,
    dir_epoch: int,
    block_m: int,
    min_quota: int,
    peers_ready: bool = True,
) -> DpRoute:
    """Reference of ``pclb_route_dp``.

    Args:
        topk_ids: int32 or int64 ``[N, top_k]`` logical expert ids of this
            rank.
        hists: ``[R, E]`` histogram every rank publishes for the layer; row
            ``rank`` is replaced by the histogram of ``topk_ids``.
        dir_entries: int64 ``[R, K]`` directory words read from the boards.
        cnt_row: int32 ``[P]`` counts of the layer.
        rank: This rank.
        dir_epoch: Epoch a directory entry must carry.
        block_m: Token granularity of the moves.
        min_quota: Smallest global move, in tokens.
        peers_ready: False when a peer misses the timeout.

    """
    ep_size, num_experts = hists.shape
    k_slots = dir_entries.shape[1]
    topo = Topology(ep_size, num_experts, k_slots)
    local_hist = expert_histogram(topk_ids, num_experts)
    home_cols = topo.home_slots()
    new_cnt = cnt_row.to(torch.int64).clone()
    if not peers_ready:
        new_cnt[home_cols] = 0
        return DpRoute(
            route_home(topk_ids, home_slot_map(num_experts, ep_size, k_slots)),
            new_cnt.to(torch.int32),
            torch.zeros(topo.num_physical, dtype=torch.int32),
            torch.zeros(num_experts, dtype=torch.int32),
            local_hist,
            None,
        )
    all_hists = hists.to(torch.int64).clone()
    all_hists[rank] = local_hist
    split = dp_layer_split(
        all_hists,
        dir_entries,
        rank=rank,
        dir_epoch=dir_epoch,
        block_m=block_m,
        min_quota=min_quota,
    )
    new_cnt[home_cols] = split.totals
    return DpRoute(
        apply_dp_split(topk_ids, split, ep_size),
        new_cnt.to(torch.int32),
        split.split_row,
        split.split_exact,
        local_hist,
        split,
    )


def _warp_sum(lanes: torch.Tensor) -> torch.Tensor:
    """Sum 32 float32 lanes as the ``__shfl_xor_sync`` butterfly does."""
    index = torch.arange(_WARP)
    for offset in (16, 8, 4, 2, 1):
        lanes = lanes + lanes[index ^ offset]
    return lanes[0]


def _block_sum(per_thread: torch.Tensor) -> torch.Tensor:
    """Sum 256 per-thread float32 partials: a butterfly per warp, then the
    warp sums in order."""
    total = torch.zeros((), dtype=torch.float32)
    for warp in per_thread.view(_BLOCK // _WARP, _WARP):
        total = total + _warp_sum(warp)
    return total


def _strided_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-thread FMA partials of ``sum(a * b)`` over a block-strided loop."""
    acc = torch.zeros(_BLOCK, dtype=torch.float32)
    for start in range(0, a.numel(), _BLOCK):
        n = min(_BLOCK, a.numel() - start)
        acc[:n] = fma_f32(a[start : start + n], b[start : start + n], acc[:n])
    return acc


def _strided_sum(a: torch.Tensor) -> torch.Tensor:
    acc = torch.zeros(_BLOCK, dtype=torch.float32)
    for start in range(0, a.numel(), _BLOCK):
        n = min(_BLOCK, a.numel() - start)
        acc[:n] = acc[:n] + a[start : start + n]
    return acc


def _lrint(x: torch.Tensor) -> int:
    return int(torch.round(x).item())


class Forecast(NamedTuple):
    """Planner forecast of one layer.

    Attributes:
        tokens: int64 ``[E]`` forecast token count of each expert: the
            updated EMA rescaled to this step's token volume.
        ema: float32 ``[E]`` updated EMA.
        cosine: float32 cosine of the old EMA and this step's histogram.
        total: This step's token count; 0 skips planning.

    """

    tokens: torch.Tensor
    ema: torch.Tensor
    cosine: torch.Tensor
    total: int


def forecast(hist: torch.Tensor, ema: torch.Tensor, decay: float) -> Forecast:
    """Reference of the planner's forecast step.

    ``ema <- decay * cos**6 * ema + hist`` with ``cos`` the cosine of ``ema``
    and ``hist`` clamped to ``[0, 1]``, then ``tokens = rint(ema * sum(hist)
    / sum(ema))``.

    Args:
        hist: ``[E]`` histogram of the layer in this step.
        ema: float32 ``[E]`` EMA before the step.
        decay: Base decay.

    """
    cur = hist.to(torch.float32)
    old = ema.to(torch.float32)
    dot = _block_sum(_strided_dot(old, cur))
    n1 = _block_sum(_strided_dot(old, old))
    n2 = _block_sum(_strided_dot(cur, cur))
    total = _block_sum(_strided_sum(cur))
    old_total = _block_sum(_strided_sum(old))
    tiny = torch.tensor(_TINY, dtype=torch.float32)
    cosine = torch.zeros((), dtype=torch.float32)
    deff = torch.zeros((), dtype=torch.float32)
    if n1 > tiny and n2 > tiny:
        raw = dot * torch.rsqrt(n1) * torch.rsqrt(n2)
        raw = torch.where(torch.isnan(raw), torch.zeros_like(raw), raw)
        cosine = raw.clamp(0.0, 1.0)
        c2 = cosine * cosine
        deff = torch.tensor(decay, dtype=torch.float32) * c2 * c2 * c2
    new_total = fma_f32(old_total, deff, total)
    if new_total > tiny and total > 0:
        rescale = total / new_total
    else:
        rescale = torch.zeros((), dtype=torch.float32)
    new_ema = fma_f32(old, deff.expand_as(old), cur)
    tokens = torch.round(new_ema * rescale).to(torch.int64).clamp(min=0)
    return Forecast(tokens, new_ema, cosine, _lrint(total))


def effective_swap_cost(
    cosine: torch.Tensor, swap_cost: int, swap_cost_floor: int
) -> int:
    """Return ``max(floor, rint(swap_cost * cos**2))``, or ``floor`` when
    ``swap_cost <= floor``."""
    floor = max(swap_cost_floor, 0)
    cost = max(swap_cost, 0)
    if cost <= floor:
        return floor
    scaled = torch.tensor(float(cost), dtype=torch.float32) * cosine * cosine
    return max(floor, _lrint(scaled))


def _ceil_to_tile_i64(a: int, bm: int) -> int:
    if a <= 0 or bm <= 1:
        return a
    if bm & (bm - 1) == 0:
        return (a + bm - 1) & ~(bm - 1)
    return (((a & _U32) + bm - 1) & _U32) // bm * bm


def _floor_to_tile_i64(a: int, bm: int) -> int:
    # No clamp; a must fit in uint32 when bm is not a power of 2.
    if bm <= 1:
        return a
    if bm & (bm - 1) == 0:
        return a & ~(bm - 1)
    return (a & _U32) // bm * bm


class _Planner:
    """Lane 0 of the planner's warp 0 for one layer: load models and the
    straggler-relief search."""

    def __init__(
        self,
        tokens: list[int],
        topo: Topology,
        *,
        block_m: int,
        mtile: bool,
        whole_expert: bool,
    ) -> None:
        self.topo = topo
        self.g = tokens
        self.bm = max(block_m, 1)
        self.tiles = mtile and self.bm > 1
        self.whole = whole_expert
        self.whole_margin = self.bm
        eh = topo.experts_per_rank
        self.home_load = [
            sum(self.cost(tokens[r * eh + o]) for o in range(eh))
            for r in range(topo.ep_size)
        ]
        self.sum_load = sum(self.home_load)

    def cost(self, g: int) -> int:
        if not self.tiles:
            return g
        return 0 if g <= 0 else _ceil_to_tile_i64(g, self.bm)

    def _entries(self, slots: list[int]) -> list[tuple[int, int, int, int]]:
        eh = self.topo.experts_per_rank
        ok = _first_valid_replicas(slots, self.topo)
        return [
            (
                q,
                slots[q] // eh,
                self.topo.replica_rank(q),
                self.cost(self.g[slots[q]]),
            )
            for q in range(len(slots))
            if ok[q]
        ]

    def _l2(self, load: list[int]) -> int:
        r = self.topo.ep_size
        return sum((r * v - self.sum_load) ** 2 for v in load)

    def fractional(self, slots: list[int]) -> tuple[int, list[int], list[int], list]:
        load = list(self.home_load)
        entries = self._entries(slots)
        x = [0] * len(entries)
        for _ in range(PLAN_ITERS if entries else 0):
            changed = False
            for i, (_, src, dst, ge) in enumerate(entries):
                nx = x[i] + ((load[src] - load[dst]) >> 1)
                if self.tiles:
                    nx = _floor_to_tile_i64(nx, self.bm)
                nx = min(max(nx, 0), ge)
                if nx != x[i]:
                    load[src] -= nx - x[i]
                    load[dst] += nx - x[i]
                    x[i] = nx
                    changed = True
            if not changed:
                break
        return max(load), load, x, entries

    def whole_moves(self, slots: list[int]) -> tuple[int, list[int], int, list]:
        load = list(self.home_load)
        entries = self._entries(slots)
        moved = 0
        for _ in range(min(len(entries), PLAN_ITERS)):
            best, best_gain = -1, 0
            for i, (_, src, dst, ge) in enumerate(entries):
                if ge <= 0:
                    continue
                if (moved >> i) & 1:
                    src, dst = dst, src
                diff = load[src] - load[dst]
                if diff > ge and min(ge, diff - ge) > best_gain:
                    best, best_gain = i, min(ge, diff - ge)
            if best < 0:
                break
            _, src, dst, ge = entries[best]
            if (moved >> best) & 1:
                src, dst = dst, src
            load[src] -= ge
            load[dst] += ge
            moved ^= 1 << best
        return max(load), load, moved, entries

    def evaluate(
        self, slots: list[int], with_flow: bool
    ) -> tuple[int, int, list[int], list[int] | None]:
        """Return the effective peak load, its spread, the per-rank loads and,
        with ``with_flow``, the tokens each replica takes."""
        peak_p, load_p, x, entries = self.fractional(slots)
        flow = None
        if with_flow:
            flow = [0] * len(slots)
            for (q, _, _, _), xi in zip(entries, x):
                flow[q] = xi
        if not self.whole:
            return peak_p, self._l2(load_p), load_p, flow
        peak_w, load_w, moved, entries_w = self.whole_moves(slots)
        if peak_w <= peak_p + self.whole_margin:
            if with_flow:
                flow = [0] * len(slots)
                for i, (q, _, _, ge) in enumerate(entries_w):
                    if (moved >> i) & 1:
                        flow[q] = ge
            return peak_w, self._l2(load_w), load_w, flow
        return peak_p + self.whole_margin, self._l2(load_p), load_p, flow

    def search(
        self, residents: list[int], *, min_quota: int, swap_cost: int
    ) -> tuple[list[int], int]:
        """Return the new replica row and the number of kept moves."""
        topo = self.topo
        eh, nrep = topo.experts_per_rank, topo.num_replica_slots
        acc = list(residents)
        base_eff, cur_l2, load, flow = self.evaluate(acc, True)
        assert flow is not None
        cur_eff, best_mx, best_net, best_k = base_eff, base_eff, -1, 0
        swapped, owner_moves = 0, [0] * topo.ep_size
        moves: list[tuple[int, int]] = []
        for sw in range(PLAN_MAX_SWAPS):
            tx, mx = -1, -1
            for r in range(topo.ep_size):
                if owner_moves[r] >= PLAN_MAX_FANOUT:
                    continue
                if load[r] > mx:
                    tx, mx = r, load[r]
            rx, evict, best_sc, mn = -1, -1, _INT64_MAX, _INT64_MAX
            if tx >= 0:
                for q in range(nrep):
                    r = topo.replica_rank(q)
                    if (swapped >> q) & 1 or r == tx or mx - load[r] < 2 * min_quota:
                        continue
                    e = acc[q]
                    unused = e < 0 or e >= topo.num_experts or e // eh == r
                    score = load[r] + (0 if unused else 2 * flow[q])
                    if score < best_sc or (score == best_sc and load[r] < mn):
                        rx, evict, best_sc, mn = r, q, score, load[r]
            if tx < 0 or rx < 0 or mx - mn < 2 * min_quota:
                break
            diff = mx - mn
            gap = diff >> 1
            best_kw = best_kp = -1
            for o in range(eh):
                e = tx * eh + o
                if any(acc[q] == e and topo.replica_rank(q) != tx for q in range(nrep)):
                    continue
                g = self.cost(self.g[e])
                if g < min_quota:
                    continue
                tie = ((_KEY_G_MAX - min(g, _KEY_G_MAX)) << 7) | (127 - o)
                if self.whole and g < diff and min(g, diff - g) >= min_quota:
                    best_kw = max(best_kw, (min(g, diff - g) << 23) | tie)
                best_kp = max(best_kp, (min(g, gap) << 23) | tie)
            if best_kw < 0 and best_kp < 0:
                break
            e_w = tx * eh + 127 - (best_kw & 127) if best_kw >= 0 else -1
            e_p = tx * eh + 127 - (best_kp & 127) if best_kp >= 0 else -1
            saved = acc[evict]
            best_c, best_l2, best_e = cur_eff, cur_l2, -1
            for cand in (e_w, e_p if e_p != e_w else -1):
                if cand < 0:
                    continue
                acc[evict] = cand
                eff, l2, _, _ = self.evaluate(acc, False)
                if eff < best_c or (eff == best_c and l2 < best_l2):
                    best_c, best_l2, best_e = eff, l2, cand
            if best_e < 0:
                acc[evict] = saved
                break
            acc[evict] = best_e
            moves.append((evict, best_e))
            swapped |= 1 << evict
            owner_moves[tx] += 1
            cur_eff, cur_l2 = best_c, best_l2
            gain = base_eff - cur_eff
            net = gain - len(moves) * swap_cost
            if (
                gain > 0
                and net >= 0
                and (net > best_net or (net == best_net and cur_eff < best_mx))
            ):
                best_k, best_net, best_mx = len(moves), net, cur_eff
            if sw + 1 < PLAN_MAX_SWAPS:
                _, _, load, flow = self.evaluate(acc, True)
                assert flow is not None
        final = list(residents)
        for q, e in moves[:best_k]:
            final[q] = e
        return final, best_k


def plan_layer(
    tokens: torch.Tensor,
    cur_all_row: torch.Tensor,
    *,
    ep_size: int,
    block_m: int,
    mtile: bool,
    whole_expert: bool,
    min_quota: int,
    swap_cost: int,
) -> tuple[torch.Tensor, int]:
    """Reference of the planner's replica search for one layer.

    Starting from the current replicas, up to four times: take the most
    loaded rank that sourced fewer than two moves, pick the coldest replica
    on another rank (idle replicas first), and try the source rank's best
    whole-fit and fractional expert there. Of the accepted moves, keep the
    prefix with the largest gain net of ``swap_cost`` per move.

    Args:
        tokens: ``[E]`` forecast token count of each expert.
        cur_all_row: ``[K*R]`` expert of each replica.
        ep_size: Number of EP ranks.
        block_m: Token granularity of the load model.
        mtile: Count loads in ``block_m`` tiles.
        whole_expert: Also model moving whole experts.
        min_quota: Smallest move, in tokens.
        swap_cost: Cost of one move, from :func:`effective_swap_cost`.

    Returns:
        The int32 ``[K*R]`` new replica row and the number of moves kept.

    """
    topo = Topology(ep_size, tokens.numel(), cur_all_row.numel() // ep_size)
    planner = _Planner(
        [int(v) for v in tokens.tolist()],
        topo,
        block_m=block_m,
        mtile=mtile,
        whole_expert=whole_expert,
    )
    row, kept = planner.search(
        [int(v) for v in cur_all_row.tolist()],
        min_quota=min_quota,
        swap_cost=swap_cost,
    )
    return torch.tensor(row, dtype=torch.int32), kept


class PullTask(NamedTuple):
    """One expert copy of the end-of-step pull: rank ``owner``'s home row
    ``row`` of every expert tensor into replica ``slot`` of ``layer``."""

    layer: int
    slot: int
    owner: int
    row: int


def pull_tasks(
    plan: torch.Tensor,
    active_layers: int,
    replica_slots_per_rank: int,
) -> list[PullTask]:
    """Return the copies the pull kernel performs for a plan, in its order."""
    tasks: list[PullTask] = []
    rows = plan.tolist()
    for layer in range(active_layers):
        for k in range(replica_slots_per_rank):
            _, need, owner, row = rows[layer][4 * k : 4 * k + 4]
            if need != 0 and len(tasks) < MAX_PULL_TASKS:
                tasks.append(PullTask(layer, k, owner, row))
    return tasks


def plan_and_pull(
    cnt: torch.Tensor,
    ema: torch.Tensor,
    own_cur: torch.Tensor,
    cur_all: torch.Tensor,
    plan: torch.Tensor,
    stats: torch.Tensor,
    scratch: torch.Tensor,
    own_dir: torch.Tensor | None,
    *,
    rank: int,
    active_layers: int,
    next_dir_epoch: int,
    block_m: int,
    mtile: bool,
    whole_expert: bool,
    min_quota: int,
    swap_cost: int,
    swap_cost_floor: int,
    ema_decay: float,
) -> list[PullTask]:
    """Reference of ``pclb_plan_and_pull``, updating the CPU tensors in place.

    The arguments are those of the op without the pull's pointer tables.

    Returns:
        The copies the pull performs.

    """
    num_layers, num_experts = ema.shape
    k_slots = own_cur.shape[1]
    ep_size = cur_all.shape[1] // k_slots
    topo = Topology(ep_size, num_experts, k_slots)
    if cnt.shape[1] != topo.num_physical:
        raise ValueError("cnt must have R * (E / R + K) columns.")
    if not 1 <= active_layers <= num_layers:
        raise ValueError("active_layers must be in [1, num_layers].")
    home_cols = topo.home_slots()
    epoch = next_dir_epoch & EPOCH_MASK
    eh = topo.experts_per_rank
    for layer in range(active_layers):
        hist = cnt[layer, home_cols].to(torch.int64)
        cnt[layer, home_cols] = 0
        fc = forecast(hist, ema[layer], ema_decay)
        ema[layer] = fc.ema
        residents = cur_all[layer].clone()
        kept = 0
        if fc.total > 0:
            cost = effective_swap_cost(fc.cosine, swap_cost, swap_cost_floor)
            residents, kept = plan_layer(
                fc.tokens,
                cur_all[layer],
                ep_size=ep_size,
                block_m=block_m,
                mtile=mtile,
                whole_expert=whole_expert,
                min_quota=min_quota,
                swap_cost=cost,
            )
        if kept:
            cur_all[layer] = residents
        copies = 0
        for k in range(k_slots):
            have = int(own_cur[layer, k])
            fin = int(residents[rank * k_slots + k])
            want = fin & EPOCH_MASK
            if want >= num_experts:
                want = have
            need = int(want != have)
            owner, row = (want // eh, want % eh) if want >= 0 else (0, 0)
            plan[layer, 4 * k : 4 * k + 4] = torch.tensor([want, need, owner, row])
            own_cur[layer, k] = want
            if own_dir is not None:
                expert = fin if 0 <= fin < num_experts else -1
                own_dir[epoch & 1, layer, k] = dir_entry(epoch, expert)
            copies += need
        scratch[layer] = 0
        stats[0] += 1
        stats[1] += int(kept == 0)
        stats[2] += copies
        stats[3] += k_slots
        stats[4] += k_slots - copies
    return pull_tasks(plan, active_layers, k_slots)
