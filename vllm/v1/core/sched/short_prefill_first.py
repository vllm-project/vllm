# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Short-prefill-first admission (`VLLM_SHORT_PREFILL_FIRST`).

Under chunked prefill, a few long prompts without a cached prefix can take the
whole step token budget for many steps, so a request with only a short prefill
left (for example a prefix-cache or KV-connector hit) cannot even start. Each
step, before the RUNNING pass, this policy:

- moves plain WAITING requests whose estimated uncached prefill is at most
  `short_tokens` ahead of the others within the first `WINDOW` of the queue,
  shortest first; a request that has waited `MAX_WAIT_S` goes ahead of them;
- moves RUNNING requests with a short prefill left ahead of the others; and
- returns a token reserve, min(`reserve_fraction` x budget, prefill tokens of
  those short requests), that long RUNNING prefill chunks leave for the WAITING
  pass. Budget the WAITING pass does not use goes back to the shortened chunks
  through the leftover budget fill (`VLLM_LONG_PREFILL_FILL_BUDGET`).

The estimate uses the queue state and prompt and cached lengths only.
"""

import itertools
import time
from typing import TYPE_CHECKING

import vllm.envs as envs
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler

WINDOW = 64
MAX_WAIT_S = 120.0


class ShortPrefillFirst:
    def __init__(self, short_tokens: int = 0, reserve_fraction: float = 0.5):
        self.short_tokens = short_tokens
        self.reserve_fraction = reserve_fraction
        # Estimates that no longer change: the connector's hit is known.
        self._uncached: dict[str, int] = {}

    @classmethod
    def from_env(cls, cache_aware_admission_window: int) -> "ShortPrefillFirst":
        tokens, _, fraction = envs.VLLM_SHORT_PREFILL_FIRST.partition(":")
        if not tokens:
            return cls()
        if cache_aware_admission_window:
            raise ValueError(
                "VLLM_SHORT_PREFILL_FIRST and cache_aware_admission_window both "
                "reorder the waiting queue; set only one."
            )
        return cls(int(tokens), float(fraction) if fraction else 0.5)

    @property
    def enabled(self) -> bool:
        return self.short_tokens > 0

    def is_long_prefill(self, request: Request) -> bool:
        return (
            request.num_computed_tokens < request.num_prompt_tokens
            and request.num_tokens - request.num_computed_tokens > self.short_tokens
        )

    def _estimate_uncached(self, scheduler: "Scheduler", request: Request) -> int:
        if (uncached := self._uncached.get(request.request_id)) is not None:
            return uncached
        cached = scheduler.kv_cache_manager.get_num_cached_tokens(request)
        connector = scheduler.connector
        external = (
            0 if connector is None else connector.peek_num_external_hit_tokens(request)
        )
        uncached = request.num_tokens - max(cached, external or 0)
        if external is not None:
            self._uncached[request.request_id] = uncached
        return uncached

    def prepare_step(self, scheduler: "Scheduler", token_budget: int) -> int:
        """Reorder the RUNNING list and the head of the WAITING queue, and
        return the token reserve for the WAITING pass."""
        if not self.enabled:
            return 0
        reserve = 0
        running = scheduler.running
        short = [
            not self.is_long_prefill(r) and r.num_computed_tokens < r.num_prompt_tokens
            for r in running
        ]
        if any(short):
            running[:] = [r for r, s in zip(running, short) if s] + [
                r for r, s in zip(running, short) if not s
            ]
        # A finished KV load holds its blocks and is admitted first.
        for request in scheduler.kv_holding_waiting:
            remaining = request.num_tokens - request.num_computed_tokens
            if (
                request.status == RequestStatus.WAITING
                and remaining <= self.short_tokens
            ):
                reserve += remaining

        head = list(itertools.islice(scheduler.waiting, WINDOW))
        slots = [
            i
            for i, r in enumerate(head)
            if r.status == RequestStatus.WAITING and not r.num_computed_tokens
        ]
        self._uncached = {
            head[i].request_id: self._uncached[head[i].request_id]
            for i in slots
            if head[i].request_id in self._uncached
        }
        keys: dict[int, tuple[int, ...]] = {}
        now = time.time()
        for i in slots:
            uncached = self._estimate_uncached(scheduler, head[i])
            if uncached <= self.short_tokens:
                keys[i] = (1, uncached, i)
                reserve += uncached
            else:
                keys[i] = (0 if now - head[i].arrival_time >= MAX_WAIT_S else 2, i)
        order = sorted(slots, key=keys.__getitem__)
        if order != slots and scheduler.policy == SchedulingPolicy.FCFS:
            reordered = list(head)
            for slot, source in zip(slots, order):
                reordered[slot] = head[source]
            scheduler.waiting.remove_requests(head)
            for request in reversed(reordered):
                scheduler.waiting.prepend_request(request)
        return min(reserve, int(self.reserve_fraction * token_budget))
