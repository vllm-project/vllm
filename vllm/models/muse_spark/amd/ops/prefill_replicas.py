# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load-aware split of large token-sharded MoE steps over the expert replicas.

With expert parallelism every rank waits at the MoE reduction for the rank
whose experts received the most routes. On a token-sharded (Ulysses) prefill
step every rank holds all routes after the gathered top-k, so every rank
computes the same split of each replicated expert's routes between its owner
and its copy (`split_routes`, two launches, no host sync):

* `_route_hist_kernel`: per block of routes, the per-rank route counts and the
  per-replica-entry route counts;
* `_split_routes_kernel`: every program sums those partial counts, balances each
  replicated expert's owner and copy rank pairwise (a few passes over the
  entries, the same integer arithmetic in every program), and sends the first
  `moved` routes (in route order) of each replicated expert to its copy,
  renumbered into the physical id `E + copy_rank * R + slot`.

Every route is computed exactly once, by its owner or by the planned copy, with
the expert's own bytes.
"""

from typing import NamedTuple

import torch

from vllm.triton_utils import tl, triton

# Pairwise balancing passes over the replica entries.
SPLIT_PASSES = 3
# Routes per program of both kernels.
_BLOCK = 1024
# Partial-count rows summed per iteration.
_PART_CHUNK = 16
# Route x replica-entry elements per sub-block of the split.
_SUB_ELEMS = 4096


class SplitTable(NamedTuple):
    """One layer's replica entries for `split_routes` (the same on every rank).

    `table` (int32, `[3 * entries_padded + E]`): per replica entry the expert,
    the copy rank and the copy slot; then each expert's entry (-1: not
    replicated)."""

    table: torch.Tensor
    num_experts: int
    world: int
    replicas: int
    num_entries: int
    entries_padded: int


def split_table(
    plan: list[tuple[int, int, int]],
    num_experts: int,
    world: int,
    replicas: int,
    device: torch.device,
) -> SplitTable:
    """The `SplitTable` of `plan` (`(expert, copy rank, copy slot)` in priority
    order)."""
    nep = max(16, triton.next_power_of_2(max(1, len(plan))))
    pad = nep - len(plan)
    entry = [-1] * num_experts
    for k, (e, _, _) in enumerate(plan):
        entry[e] = k
    fields = [
        [e for e, _, _ in plan] + [0] * pad,
        [c for _, c, _ in plan] + [0] * pad,
        [s for _, _, s in plan] + [0] * pad,
        entry,
    ]
    table = torch.tensor(sum(fields, []), dtype=torch.int32, device=device)
    return SplitTable(table, num_experts, world, replicas, len(plan), nep)


@triton.jit
def _route_hist_kernel(
    ids_ptr,
    table_ptr,
    rank_part_ptr,
    entry_part_ptr,
    num_routes,
    E: tl.constexpr,
    PER: tl.constexpr,
    WORLD: tl.constexpr,
    NE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One row of partial counts per program: no atomics, no zeroing.
    pid = tl.program_id(0)
    j = pid * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(ids_ptr + j, mask=j < num_routes, other=-1)
    valid = (ids >= 0) & (ids < E)
    rank_bins = tl.arange(0, WORLD)
    # Invalid lanes are counted in bin 0 and subtracted.
    hr = tl.histogram(tl.where(valid, ids // PER, 0), WORLD)
    hr -= tl.where(rank_bins == 0, BLOCK - tl.sum(valid.to(tl.int32)), 0)
    tl.store(rank_part_ptr + pid * WORLD + rank_bins, hr)
    ent = tl.load(table_ptr + 3 * NE + ids, mask=valid, other=-1)
    has = ent >= 0
    entry_bins = tl.arange(0, NE)
    he = tl.histogram(tl.where(has, ent, 0), NE)
    he -= tl.where(entry_bins == 0, BLOCK - tl.sum(has.to(tl.int32)), 0)
    tl.store(entry_part_ptr + pid * NE + entry_bins, he)


@triton.jit
def _split_routes_kernel(
    ids_ptr,
    out_ptr,
    table_ptr,
    rank_part_ptr,
    entry_part_ptr,
    num_parts,
    num_routes,
    num_entries,
    E: tl.constexpr,
    PER: tl.constexpr,
    WORLD: tl.constexpr,
    R: tl.constexpr,
    NE: tl.constexpr,
    PASSES: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    SUB: tl.constexpr,
):
    pid = tl.program_id(0)
    ranks = tl.arange(0, WORLD)
    i = tl.arange(0, NE)
    im = i < num_entries
    # The step's per-rank and per-entry route counts, and each entry's routes
    # in the programs before this one.
    rank_load = tl.zeros((WORLD,), dtype=tl.int32)
    n = tl.zeros((NE,), dtype=tl.int32)
    before = tl.zeros((NE,), dtype=tl.int32)
    for p0 in range(0, num_parts, CHUNK):
        pr = p0 + tl.arange(0, CHUNK)
        pm = pr < num_parts
        rl = tl.load(
            rank_part_ptr + pr[:, None] * WORLD + ranks[None, :],
            mask=pm[:, None],
            other=0,
        )
        el = tl.load(
            entry_part_ptr + pr[:, None] * NE + i[None, :], mask=pm[:, None], other=0
        )
        rank_load += tl.sum(rl, axis=0)
        n += tl.sum(el, axis=0)
        before += tl.sum(tl.where((pr < pid)[:, None], el, 0), axis=0)
    e = tl.load(table_ptr + i, mask=im, other=0)
    cp = tl.load(table_ptr + NE + i, mask=im, other=0)
    slot = tl.load(table_ptr + 2 * NE + i, mask=im, other=0)
    own = e // PER
    # Pairwise balancing, in entry order: move half the owner-copy difference,
    # within the expert's routes. A move never raises the pair's larger count,
    # so the busiest rank's count never rises.
    moved = tl.zeros((NE,), dtype=tl.int32)
    for it in range(PASSES * NE):
        k = it % NE
        sel = i == k
        o = tl.sum(tl.where(sel, own, 0))
        c = tl.sum(tl.where(sel, cp, 0))
        nk = tl.sum(tl.where(sel, n, 0))
        mk = tl.sum(tl.where(sel, moved, 0))
        diff = tl.sum(tl.where(ranks == o, rank_load, 0)) - tl.sum(
            tl.where(ranks == c, rank_load, 0)
        )
        d = tl.where(diff >= 0, diff >> 1, -((-diff) >> 1))
        d = tl.minimum(tl.maximum(d, -mk), nk - mk)
        d = tl.where(k < num_entries, d, 0)
        moved = tl.where(sel, moved + d, moved)
        rank_load += tl.where(ranks == c, d, 0) - tl.where(ranks == o, d, 0)
    target = E + cp * R + slot
    # This program's routes, SUB at a time: an entry's first `moved` routes (in
    # route order) go to its copy.
    for sb in range(0, BLOCK, SUB):
        j = pid * BLOCK + sb + tl.arange(0, SUB)
        jm = j < num_routes
        ids = tl.load(ids_ptr + j, mask=jm, other=-1)
        valid = (ids >= 0) & (ids < E)
        ent = tl.load(table_ptr + 3 * NE + ids, mask=valid, other=-1)
        hit = ent[:, None] == i[None, :]
        hits = hit.to(tl.int32)
        order = tl.cumsum(hits, axis=0) - 1 + before[None, :]
        order = tl.sum(tl.where(hit, order, 0), 1)
        limit = tl.sum(tl.where(hit, moved[None, :], 0), 1)
        phys = tl.sum(tl.where(hit, target[None, :], 0), 1)
        out = tl.where((ent >= 0) & (order < limit), phys, ids)
        tl.store(out_ptr + j, out, mask=jm)
        before += tl.sum(hits, axis=0)


def split_routes(state: SplitTable, topk_ids: torch.Tensor) -> torch.Tensor:
    """`topk_ids` `[T, top_k]` (int32 logical ids) with the routes sent to
    copies renumbered into physical ids; the same on every rank."""
    assert topk_ids.dtype == torch.int32
    flat = topk_ids.contiguous().view(-1)
    num_routes = flat.numel()
    nparts = triton.cdiv(num_routes, _BLOCK)
    nep, world = state.entries_padded, state.world
    per = state.num_experts // world
    device = flat.device
    rank_part = torch.empty((nparts, world), dtype=torch.int32, device=device)
    entry_part = torch.empty((nparts, nep), dtype=torch.int32, device=device)
    out = torch.empty_like(flat)
    if num_routes == 0:
        return out.view(topk_ids.shape)
    _route_hist_kernel[(nparts,)](
        flat,
        state.table,
        rank_part,
        entry_part,
        num_routes,
        E=state.num_experts,
        PER=per,
        WORLD=world,
        NE=nep,
        BLOCK=_BLOCK,
        num_warps=4,
    )
    _split_routes_kernel[(nparts,)](
        flat,
        out,
        state.table,
        rank_part,
        entry_part,
        nparts,
        num_routes,
        state.num_entries,
        E=state.num_experts,
        PER=per,
        WORLD=world,
        R=state.replicas,
        NE=nep,
        PASSES=SPLIT_PASSES,
        CHUNK=_PART_CHUNK,
        BLOCK=_BLOCK,
        SUB=min(_BLOCK, max(16, _SUB_ELEMS // nep)),
        num_warps=4,
    )
    return out.view(topk_ids.shape)
