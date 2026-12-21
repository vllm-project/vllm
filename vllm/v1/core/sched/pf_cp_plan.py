# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill context parallelism (PFCP) across the DP ranks of a DEP prefill group:
the step plan. Pure Python (no torch): the scheduler builds it from the one DP
exchange of the step, every rank derives the same plan, and the model runner reads
it from the SchedulerOutput.

Under DEP prefill every DP rank owns whole requests and all ranks step in lockstep
(MoE all-to-all), so a step costs the busiest rank. A request with more than
``threshold`` prompt tokens left is *pooled*: its owner does not schedule it in the
running loop; after the exchange its next chunk is cut into contiguous slices that
fill the other ranks' spare budget of the same step ("water-fill"). The owner keeps
the request (KV, prefix cache, KDA state, P->D hand-off) and computes the *last*
slice, so the final KDA / conv state, the KV of its own slice and the last token's
hidden state are produced where they are kept; helpers compute earlier slices and
only their KV rows travel back (DSA layers gather every slice's new KV anyway).

Exchange layout (int64, summed over the DP group; every rank writes only its own
section): per rank ``[room, (ctx, left, arrival) x slots]``.
  room     KV tokens this rank can host for a helper slice this step (temporary
           blocks: the request's context plus the earlier slices plus its own).
  ctx      pooled request's computed tokens (its chunk starts there).
  left     tokens the owner offers this step (prompt left, capped by its own KV
           headroom); 0 = empty slot.
  arrival  ms timestamp of the request's pool entry (global order: oldest first;
           ties by owner rank, then slot).
Free budget per rank = step budget - the rank's exchanged scheduled-token count
(the DP exchange already carries it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

CHUNK = 16  # FlashKDA chunk: every slice but the last is a multiple of it
FIELDS = 3  # (ctx, left, arrival) per slot


@dataclass(frozen=True)
class CpSlice:
    rank: int  # DP rank computing the slice
    start: int  # offset inside the request's chunk
    tokens: int


@dataclass(frozen=True)
class CpReq:
    """One pooled request's chunk of this step, in token order (owner last)."""

    owner: int
    slot: int  # owner-local pool slot (helpers name the pseudo-request by it)
    ctx: int  # computed tokens before the chunk
    tokens: int  # chunk length = sum of slice tokens
    slices: tuple[CpSlice, ...]

    @property
    def multi(self) -> bool:
        return len(self.slices) > 1

    def pseudo_id(self) -> str:
        return pseudo_request_id(self.owner, self.slot)


def pseudo_request_id(owner: int, slot: int) -> str:
    return f"pfcp-{owner}-{slot}"


@dataclass
class CpStepPlan:
    """The step's plan (identical on every DP rank)."""

    rank: int
    world: int
    reqs: list[CpReq] = field(default_factory=list)
    # tokens each rank computes for pooled requests this step
    cp_tokens: list[int] = field(default_factory=list)

    @property
    def active(self) -> bool:
        """Whether any request runs on more than one rank (collective step)."""
        return any(r.multi for r in self.reqs)

    def local(self) -> list[tuple[int, int]]:
        """(request index, slice index) of this rank's slices, in plan order."""
        return [
            (i, p)
            for i, r in enumerate(self.reqs)
            for p, s in enumerate(r.slices)
            if s.rank == self.rank
        ]


# Gate mode of a step (in-server A/B arms). It rides in the high bits of DP rank
# 0's room field, so every rank derives the same plan even while the ranks pick
# up an arm switch a step apart (a per-rank gate could disagree on whether a
# step is collective and hang the CP layer exchanges).
MODE_GATED = 0  # the configured CpGate decides (default)
MODE_NEVER = 1  # pool ordering only: pooled prompts always run owner-only
MODE_UNGATED = 2  # every step with a slice plan runs CP
MODE_SHIFT = 48
ROOM_MASK = (1 << MODE_SHIFT) - 1


def config_mode(prefill_cp_mode: str) -> tuple[int, str]:
    """SchedulerConfig.prefill_cp_mode -> (gate mode, A/B arm label)."""
    return {
        "pool": (MODE_NEVER, "P"),
        "ungated": (MODE_UNGATED, "C"),
    }.get(prefill_cp_mode, (MODE_GATED, "B"))


def section_size(slots: int) -> int:
    return 1 + FIELDS * slots


def encode_section(
    room: int, entries: list[tuple[int, int, int]], slots: int, mode: int = 0
) -> list[int]:
    """This rank's exchange section. entries: (ctx, left, arrival_ms) per slot,
    at most ``slots`` (slot index = position); ``mode``: this rank's gate mode
    (only DP rank 0's is used)."""
    assert len(entries) <= slots
    room = min(max(int(room), 0), ROOM_MASK)
    out = [room | (int(mode) << MODE_SHIFT)]
    for i in range(slots):
        if i < len(entries):
            ctx, left, arr = entries[i]
            out += [int(ctx), max(int(left), 0), int(arr)]
        else:
            out += [0, 0, 0]
    return out


def decode(
    vec: list[int], world: int, slots: int
) -> tuple[list[int], list[tuple[int, int, int, int, int]]]:
    """(rooms, pooled) from the summed sections; pooled = (arrival, owner, slot,
    ctx, left) for every non-empty slot, in global order."""
    n = section_size(slots)
    assert len(vec) >= world * n
    rooms: list[int] = []
    pooled: list[tuple[int, int, int, int, int]] = []
    for r in range(world):
        sec = vec[r * n : (r + 1) * n]
        rooms.append(int(sec[0]) & ROOM_MASK)
        for i in range(slots):
            ctx, left, arr = (int(x) for x in sec[1 + FIELDS * i : 1 + FIELDS * (i + 1)])
            if left > 0:
                pooled.append((arr, r, i, ctx, left))
    pooled.sort()
    return rooms, pooled


def decode_mode(vec: list[int]) -> int:
    """The step's gate mode: DP rank 0's (the same on every rank)."""
    return int(vec[0]) >> MODE_SHIFT if vec else MODE_GATED


def plan_slices(
    free: list[int],
    owner: int,
    tokens: int,
    *,
    cp_min: int = 512,
    cp_k: int = 16,
    ctx: int = 0,
    room: list[int] | None = None,
    total_align: int = 1,
    owner_last: bool = True,
) -> list[CpSlice]:
    """Water-fill one pooled request's next chunk onto the ranks' free budget.

    ``free[r]``: tokens rank r can still take this step (the same list on every
    rank). Helpers are ranks other than the owner with at least ``cp_min`` free,
    most free first (ties: lower rank), at most ``cp_k - 1``. A helper slice needs
    ``ctx + start + n`` KV tokens of temporary room (``room[r]``, None = no bound).
    The owner takes the last slice within its own free budget (no slice if it has
    less than one 16-token chunk free); a remainder that alignment or ``cp_min``
    leaves shortens the chunk. The chunk length is ``tokens``
    if that fits, else the fitting length rounded down to ``total_align`` (Mamba
    block alignment of a chunk that does not end the prompt). Every slice
    boundary is a multiple of 16 from the chunk start. Returns [] if nothing fits.

    ``owner_last=False`` reproduces the prototype's owner-first order (tests).
    """
    tokens = int(tokens)
    if tokens <= 0:
        return []
    # The owner computes the last slice: without a 16-token chunk of its own
    # budget the request waits (its local work goes first; see the pool guard).
    own = free[owner] if 0 <= owner < len(free) else 0
    if own < CHUNK:
        return []
    cand = [(f, r) for r, f in enumerate(free) if r != owner and f >= cp_min]
    cand.sort(key=lambda x: (-x[0], x[1]))
    cand = cand[: max(cp_k - 1, 0)]
    if not owner_last:
        return _owner_first(own, owner, cand, tokens, cp_min)
    # Helper capacities in fill order (16-aligned; KV room bounds ctx + start + n).
    caps: list[tuple[int, int]] = []
    off = 0
    for f, r in cand:
        n = f if room is None else min(f, room[r] - ctx - off)
        n = (n // CHUNK) * CHUNK
        if n < cp_min:
            continue
        caps.append((r, n))
        off += n
    fit = own + off
    total = tokens
    if total > fit:
        total = fit
        if total_align > 1:
            total = (total // total_align) * total_align
        total = (total // CHUNK) * CHUNK
    if total <= 0:
        return []
    # The owner keeps (at most) its own budget, sized so that the helpers' part
    # is 16-aligned; helpers cover the rest in order with pieces >= cp_min. A
    # piece that would be smaller shortens the chunk (it runs next step).
    for _ in range(len(caps) + 2):
        n_own = min(own, total)
        n_own -= (n_own - total) % CHUNK
        if n_own <= 0:
            return []
        rest = total - n_own
        out: list[CpSlice] = []
        off = 0
        for r, cap in caps:
            if rest <= 0:
                break
            n = min(cap, rest)
            if n < cp_min:
                break
            out.append(CpSlice(r, off, n))
            off += n
            rest -= n
        if rest == 0:
            out.append(CpSlice(owner, off, n_own))
            return out
        total -= rest
        if total < tokens and total_align > 1:
            total = (total // total_align) * total_align
        if total <= 0:
            return []
    return []


def _owner_first(own, owner, cand, tokens, cp_min) -> list[CpSlice]:
    """The prototype's order: owner first, then helpers; tails fold into the last."""
    order = [(own, owner)] + cand
    total = min(tokens, sum(f for f, _ in order))
    out: list[CpSlice] = []
    off = 0
    for i, (f, r) in enumerate(order):
        if off >= total:
            break
        n = min(f, total - off)
        rest = total - off - n
        if 0 < rest < cp_min or i == len(order) - 1:
            n = total - off
        else:
            n = (n // CHUNK) * CHUNK
            if n <= 0:
                continue
        out.append(CpSlice(r, off, n))
        off += n
    return out


@dataclass(frozen=True)
class CpGate:
    """When a CP step pays. A DEP step costs its busiest rank: step time
    ~ ``base + L`` token-equivalents, L = the busiest rank's tokens (+ the CP
    cost on a collective step). The alternative to a CP plan is the same step
    with every pooled request owner-only (its stock chunk within the owner's
    budget; the rest of the prompt runs in later steps). CP is engaged only if
    it processes more tokens per unit of step time than that alternative:

        W_cp / (base + L_cp + cost)  >  W_own / (base + L_own)

    W = tokens the step computes over all ranks. So CP runs when the other
    ranks have budget that would otherwise go unused (an imbalanced step) and
    the exchange is cheap enough; on a balanced or saturated step it does not
    (the long prompt then advances by stock chunks).

    cost = ``fixed`` + ``ctx_ppm`` per million context tokens of each
    multi-slice request (owner -> helper context KV); ``helper_pct`` % of a
    token per helper-slice token is added to that helper's load (transitions).

    Calibration (token-equivalents are roughly layer-count
    independent): DEP16 + CP16 L24 NVFP4, prototype exchange: slope 8.8 us per
    busiest-rank token, base 11.2 ms = ~1270 tokens; CP overhead 34 ms at ctx 0
    -> 44.6 ms at ctx 48K = fixed ~3900 + ~24K ppm. The pf_cp_xk symmetric-
    memory exchange measured 16-17 ms per CP step at 93 layers (~500 tokens).
    ``CpGate(base=0)`` with zero cost engages CP whenever it computes more
    tokens per busiest-rank token than owner-only (the original ungated behaviour)."""

    base: int = 0
    fixed: int = 0
    ctx_ppm: int = 0
    helper_pct: int = 0
    # never engage (MODE_NEVER: the pool's ordering without CP)
    never: bool = False

    def cost(self, reqs: list[CpReq]) -> float:
        multi = [r for r in reqs if r.multi]
        if not multi:
            return 0.0
        return self.fixed + sum(r.ctx for r in multi) * self.ctx_ppm / 1e6

    def step(self, counts: list[int], plan: CpStepPlan) -> tuple[int, float]:
        """(tokens computed, modelled step time) of a plan."""
        load = [float(c) for c in counts]
        for r in plan.reqs:
            for s in r.slices:
                load[s.rank] += s.tokens
                if s.rank != r.owner:
                    load[s.rank] += s.tokens * self.helper_pct / 100.0
        work = sum(counts) + sum(plan.cp_tokens)
        return work, self.base + max(load) + self.cost(plan.reqs)

    def engage(
        self, counts: list[int], cp: CpStepPlan, own: CpStepPlan
    ) -> bool:
        if self.never or not cp.active:
            return False
        w_cp, t_cp = self.step(counts, cp)
        w_own, t_own = self.step(counts, own)
        if t_own <= 0:
            return w_cp > 0
        return w_cp * t_own > w_own * t_cp


def _owner_only(free: list[int], owner: int, left: int) -> list[CpSlice]:
    """The pooled request's chunk on its owner alone (no exchange): up to the
    owner's free budget, 16-aligned unless it ends the offer. The owner's
    scheduler applies the stock chunk clamps (Mamba split, lookahead) to it, so
    no block alignment is imposed here."""
    own = free[owner] if 0 <= owner < len(free) else 0
    n = min(int(left), own)
    if n < left:
        n = (n // CHUNK) * CHUNK
    if n <= 0:
        return []
    return [CpSlice(owner, 0, n)]


def plan_step(
    *,
    rank: int,
    world: int,
    budget: int,
    counts: list[int],
    rooms: list[int],
    pooled: list[tuple[int, int, int, int, int]],
    cp_min: int = 512,
    cp_k: int = 16,
    total_align: int = 1,
    gate: CpGate | None = None,
    fallback: bool = False,
    free_cost: list[float] | None = None,
    cost_c0: int = 0,
) -> CpStepPlan:
    """Every pooled request (global order) water-fills the ranks' free budget
    left by the local schedules (``counts``) and the earlier pooled requests.
    Helper room is charged per request (a helper hosts at most one slice of each
    request; its temporary KV is ctx + start + n).

    ``fallback``: a pooled request that gets no slice plan (nothing fits the
    group's free budget at the block alignment) runs owner-only within the
    owner's free budget instead of waiting (the stock chunker would have run it).
    ``gate``: if the step's multi-slice plan computes fewer tokens per unit of
    modelled step time than the same step owner-only (CpGate), the owner-only
    plan is used (no collective step).
    ``free_cost`` (time-unit step cap, SchedulerConfig.prefill_time_cap): the
    step cost each rank has left (token units of ``chunk_cost`` with
    ``cost_c0``); a rank's free budget for a pooled request is then also
    bounded by the tokens that fit its remaining cost at that request's
    context, so a long-context chunk takes fewer tokens instead of setting the
    step time."""
    plan = _plan_step(
        rank, world, budget, counts, rooms, pooled, cp_min, cp_k, total_align,
        fallback, multi=True, free_cost=free_cost, cost_c0=cost_c0,
    )
    if gate is not None and plan.active:
        own = _plan_step(
            rank, world, budget, counts, rooms, pooled, cp_min, cp_k,
            total_align, fallback, multi=False, free_cost=free_cost,
            cost_c0=cost_c0,
        )
        if not gate.engage(counts, plan, own):
            return own
    return plan


def chunk_cost(n: int, ctx: int, c0: int) -> float:
    """Step-model cost of an n-token chunk after ctx computed tokens, in token
    units (SchedulerConfig.prefill_context_cost_c0 = per-token / per-token-x-
    context cost ratio): n (1 + (ctx + n / 2) / c0)."""
    return n * (1.0 + (ctx + 0.5 * n) / c0)


def cost_tokens(cost_left: float, ctx: int, c0: int) -> int:
    """Most tokens after ctx computed ones whose chunk_cost fits cost_left."""
    if cost_left <= 0:
        return 0
    a = 0.5 / c0
    b = 1.0 + ctx / c0
    return max(int((math.sqrt(b * b + 4 * a * cost_left) - b) / (2 * a)), 0)


def _plan_step(
    rank, world, budget, counts, rooms, pooled, cp_min, cp_k, total_align,
    fallback, *, multi: bool, free_cost=None, cost_c0: int = 0,
) -> CpStepPlan:
    free = [max(budget - c, 0) for c in counts]
    fcost = list(free_cost) if free_cost is not None and cost_c0 > 0 else None
    room = list(rooms)
    plan = CpStepPlan(rank, world, [], [0] * world)
    for _arr, owner, slot, ctx, left in pooled:
        sl: list[CpSlice] = []
        fr = fo = free
        if fcost is not None:
            # slices sit at ctx + start (start < left = the offer): price them at the
            # chunk's far end (conservative); an owner-only chunk starts at ctx
            far = ctx + int(left)
            fr = [min(f, cost_tokens(c, far, cost_c0)) for f, c in zip(free, fcost)]
            fo = [min(f, cost_tokens(c, ctx, cost_c0)) for f, c in zip(free, fcost)]
        if multi:
            sl = plan_slices(
                fr,
                owner,
                left,
                cp_min=cp_min,
                cp_k=cp_k,
                ctx=ctx,
                room=room,
                total_align=total_align,
            )
        if not sl and (fallback or not multi):
            sl = _owner_only(fo, owner, left)
        if not sl:
            continue
        for s in sl:
            free[s.rank] = max(free[s.rank] - s.tokens, 0)
            if fcost is not None:
                fcost[s.rank] -= chunk_cost(s.tokens, ctx + s.start, cost_c0)
            plan.cp_tokens[s.rank] += s.tokens
            if s.rank != owner:
                room[s.rank] -= ctx + s.start + s.tokens
        plan.reqs.append(
            CpReq(owner, slot, ctx, sum(s.tokens for s in sl), tuple(sl))
        )
    return plan


def head_shards(heads: int, world: int) -> list[tuple[int, int]]:
    """Contiguous head ranges [lo, hi) per rank for the head-sharded KDA scan
    (sizes differ by at most one; ranks past ``heads`` get empty ranges)."""
    base, extra = divmod(heads, world)
    out = []
    lo = 0
    for r in range(world):
        n = base + (1 if r < extra else 0)
        out.append((lo, lo + n))
        lo += n
    return out
