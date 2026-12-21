# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler side of prefill context parallelism (PFCP); the plan itself is
pf_cp_plan.py, the per-layer exchanges models/kimi_k3/nvidia/ops/pf_cp.py.

Per step, on every DP rank of the prefill group (lockstep, one DP exchange):
  1. ``begin_step``: up to ``slots`` running prompts with more than
     ``threshold`` prompt tokens left (oldest pool entry first) are pooled; the
     running loop skips them (they are not in the local schedule).
  2. The DP exchange carries this rank's section (helper room + pooled
     requests' (ctx, offer, arrival)) next to the scheduled-token counts.
  3. ``apply``: every rank derives the same CpStepPlan (pf_cp_plan.plan_step)
     from the summed exchange and the step budget, then
       * owner: allocates KV for the whole chunk (helpers' KV rows are written
         into the owner's cache by the DSA layers) and schedules only its last
         slice locally; the runner gets num_computed_tokens = ctx + skip so the
         slice's positions and slots are right; after the step the request
         advances by the whole chunk;
       * helper: a pseudo-request (``pfcp-<owner>-<slot>``; placeholder token
         ids, filled on device from the owner's ids; temporary blocks for
         ctx + start + n tokens, never cached) computes its slice; it is freed
         when the step's output arrives.
  4. The DP prefill pull-up then fills toward the busiest rank's count
     including the CP slices.
The SchedulerOutput carries a PfcpStepOutput for the model runner.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.v1.core.sched import pf_cp_plan as PP

if TYPE_CHECKING:
    from vllm.v1.request import Request


@dataclass
class PfcpStepOutput:
    """What the model runner needs for a step with pooled requests."""

    plan: PP.CpStepPlan
    # owner side: request id -> (plan index, skip = tokens of the earlier
    # slices, chunk tokens)
    owner: dict[str, tuple[int, int, int]] = field(default_factory=dict)
    # helper side: pseudo request id -> (plan index, slice index)
    helpers: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def collective(self) -> bool:
        """Every DP rank runs the CP layer collectives this step."""
        return self.plan.active


def prompt_left(request: Request) -> int:
    return request.num_prompt_tokens - request.num_computed_tokens


class PfcpState:
    def __init__(
        self,
        *,
        threshold: int,
        min_slice: int,
        max_slices: int,
        slots: int,
        dp_rank: int,
        dp_size: int,
        total_align: int = 1,
        gate: PP.CpGate | None = None,
        fallback: bool = True,
    ):
        self.threshold = threshold
        # CP only on steps where it saves more than it costs (pf_cp_plan.CpGate);
        # otherwise (and when no slice plan fits) pooled requests run owner-only.
        self.gate = gate
        self.fallback = fallback
        # In-server A/B (K31_PFCP_AB_FILE): False = this rank pools nothing
        self.enabled = True
        # This rank's gate mode (pf_cp_plan.MODE_*); a step uses DP rank 0's
        self.mode = PP.MODE_GATED
        self._never = PP.CpGate(never=True)
        self.min_slice = min_slice
        self.max_slices = max_slices
        self.slots = slots
        self.rank = dp_rank
        self.world = dp_size
        self.total_align = max(int(total_align), 1)
        # request id -> pool entry time (ms); kept while the request is pooled
        self.entry_ms: dict[str, int] = {}
        self.pool: list[Request] = []
        self.pool_ids: set[str] = set()
        self._offers: list[int] = []
        # set by the DP engine core while the DP engines run: an idle rank still
        # schedules (and may host helper slices)
        self.helper_ready = False
        # helper pseudo requests of steps whose output has not arrived
        self.inflight_helpers: dict[str, Request] = {}
        self.stats = dict(steps=0, cp_steps=0, cp_tokens=0, helper_tokens=0)

    # -- 1. pool ---------------------------------------------------------------
    def begin_step(self, running: list[Request]) -> set[str]:
        now = int(time.time() * 1000)
        if not self.enabled:
            self.entry_ms.clear()
            self.pool = []
            self.pool_ids = set()
            return self.pool_ids
        cands = [
            r
            for r in running
            if prompt_left(r) > self.threshold and not r.is_finished()
        ]
        live = {r.request_id for r in cands}
        for rid in list(self.entry_ms):
            if rid not in live:
                del self.entry_ms[rid]
        for r in cands:
            self.entry_ms.setdefault(r.request_id, now)
        cands.sort(key=lambda r: (self.entry_ms[r.request_id], r.request_id))
        self.pool = cands[: self.slots]
        self.pool_ids = {r.request_id for r in self.pool}
        return self.pool_ids

    def drop(self, request_id: str) -> None:
        """Take a request preempted after ``begin_step`` out of this step's pool.

        The pool is built from the running list at the start of the step; the
        running loop can then preempt a pooled request (it is skipped there, so
        it is often the last running request, the FCFS victim). Left in the
        pool, the exchange would offer it and the CP plan or the unoffered
        fallback would schedule a request that is no longer running. Called
        before ``section``, so the slot indices sent in the exchange stay
        consistent; ``pool_ids`` is updated in place (the running loop holds it).
        """
        if request_id not in self.pool_ids:
            return
        self.pool = [r for r in self.pool if r.request_id != request_id]
        self.pool_ids.discard(request_id)
        self.entry_ms.pop(request_id, None)

    # -- 2. exchange section ---------------------------------------------------
    def section(
        self, room_tokens: int, offer_cap: int, lend_if_offering: bool = True
    ) -> list[int]:
        """``room_tokens``: KV tokens this rank can hold for helper slices;
        ``offer_cap``: KV tokens it can still allocate for its own pooled
        chunks (shared by the pooled requests in order).
        ``lend_if_offering`` False: no helper room if this rank offers a chunk
        (one budget for both roles)."""
        entries = []
        self._offers = []
        cap = max(offer_cap, 0)
        for r in self.pool:
            offer = min(prompt_left(r), cap)
            if self.total_align > 1:
                # A CP chunk never crosses a Mamba block boundary.
                # Prefill checkpoints (prefix-cache state snapshots) are taken
                # at interior block boundaries of a chunk by the rank computing
                # them, which for a helper slice is not the owner; capped at
                # the next boundary, the only boundary a chunk reaches is its
                # end, whose state the owner (last slice) computes itself.
                ctx = r.num_computed_tokens
                offer = min(offer, self.total_align - ctx % self.total_align)
            if offer < prompt_left(r):
                # a chunk that does not end the prompt ends on a block boundary
                end = r.num_computed_tokens + offer
                offer = max(
                    (end // self.total_align) * self.total_align
                    - r.num_computed_tokens,
                    0,
                )
            if offer < PP.CHUNK:
                offer = 0
            cap -= offer
            self._offers.append(offer)
            entries.append((r.num_computed_tokens, offer, self.entry_ms[r.request_id]))
        if not lend_if_offering and any(self._offers):
            room_tokens = 0
        return PP.encode_section(
            max(room_tokens, 0), entries, self.slots, self.mode
        )

    def section_size(self) -> int:
        return PP.section_size(self.slots)

    # -- 3. plan ---------------------------------------------------------------
    def plan(
        self,
        budget: int,
        counts: list[int],
        cp_vec: list[int],
        free_cost: list[float] | None = None,
        cost_c0: int = 0,
    ) -> PP.CpStepPlan:
        rooms, pooled = PP.decode(cp_vec, self.world, self.slots)
        mode = PP.decode_mode(cp_vec)
        gate = (
            self._never
            if mode == PP.MODE_NEVER
            else None
            if mode == PP.MODE_UNGATED
            else self.gate
        )
        plan = PP.plan_step(
            rank=self.rank,
            world=self.world,
            budget=budget,
            counts=counts,
            rooms=rooms,
            pooled=pooled,
            cp_min=self.min_slice,
            cp_k=self.max_slices,
            total_align=self.total_align,
            gate=gate,
            fallback=self.fallback,
            free_cost=free_cost,
            cost_c0=cost_c0,
        )
        self.stats["steps"] += 1
        if plan.active:
            self.stats["cp_steps"] += 1
        elif plan.reqs:
            self.stats["owner_only_steps"] = self.stats.get("owner_only_steps", 0) + 1
        return plan

    def pooled_request(self, slot: int) -> Request:
        return self.pool[slot]
