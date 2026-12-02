# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admission ordering for the FCFS scheduler's waiting queues.

``SchedulerConfig.prefill_admission`` selects an :class:`AdmissionOrder`
(default ``"fcfs"``: none, arrival order). Before each scheduling pass the
scheduler sorts its waiting queues by the order's :meth:`AdmissionOrder.key`
(smaller first) and, where two queues compete for the next admission, admits
from the one whose head ranks first. This generalizes the call site of
cache-aware admission (``cache_aware_admission_window``) to whole-queue
policies that rank requests by the prompt work they have left:

- ``hrrn``: highest response ratio next. Requests are ranked by
  wait / uncached prompt tokens left (the response ratio
  (wait + service) / service is monotonic in it); requests waiting longer than
  ``prefill_admission_max_wait_s`` go first, in arrival order, which bounds
  the wait of long prompts.
- ``spf``: shortest prefill first, over every waiting queue including
  requests that already hold their KV (loaded P/D transfers). A request ranks
  by arrival order once ``prefill_admission_spf_guard_tokens`` tokens have
  been scheduled since it was first ranked (starvation guard).

Both use prompt sizes and arrival times only, never output lengths. The
uncached work subtracts the KV connector's external hit when the connector
has a finished lookup at hand (``KVConnectorBase_V1.peek_external_hit``); a
hit seen once is remembered until the request leaves the scheduler.

Subclasses can register further orders in ``ADMISSION_ORDERS``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from vllm.config import SchedulerConfig
    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorBase_V1
    from vllm.v1.core.sched.request_queue import RequestQueue
    from vllm.v1.request import Request


class AdmissionOrder:
    """Ranks waiting requests for admission; smaller keys are admitted first.

    The scheduler calls :meth:`begin_pass` once per scheduling pass, then
    sorts its waiting queues (:meth:`sort`) and compares queue heads
    (:meth:`goes_first`) with keys computed at that pass's time.
    """

    # Whether requests that already hold KV blocks (kv_holding_waiting) are
    # ranked too. When False they keep being admitted before every other
    # waiting request, as with arrival order.
    ranks_kv_holding: ClassVar[bool] = False

    def __init__(
        self,
        scheduler_config: SchedulerConfig,
        connector: KVConnectorBase_V1 | None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.scheduler_config = scheduler_config
        self.connector = connector
        self.clock = clock
        self.now = clock()
        # request id -> external hit tokens last seen (kept when the
        # connector drops its lookup result before admission).
        self._hits: dict[str, int] = {}

    def begin_pass(self) -> None:
        self.now = self.clock()

    def key(self, request: Request, holds_kv_blocks: bool) -> tuple:
        raise NotImplementedError

    def on_step(self, num_scheduled_tokens: int) -> None:
        """Called after each scheduling pass with the tokens it scheduled."""

    def forget(self, request_id: str) -> None:
        """Called when a request leaves the scheduler."""
        self._hits.pop(request_id, None)

    def prompt_left(self, request: Request, holds_kv_blocks: bool) -> int:
        """Tokens the request still has to compute before it decodes, net of
        the connector's external hit when one is known."""
        if holds_kv_blocks:
            return request.num_tokens - request.num_computed_tokens
        hit = (
            self.connector.peek_external_hit(request)
            if self.connector is not None
            else None
        )
        if hit is not None:
            self._hits[request.request_id] = hit
        else:
            hit = self._hits.get(request.request_id, 0)
        return request.num_tokens - max(request.num_computed_tokens, hit)

    def sort(self, queue: RequestQueue, holds_kv_blocks: bool) -> None:
        """Reorder ``queue`` (a FCFS queue) by key, stably."""
        if len(queue) < 2:
            return
        current = list(queue)
        ordered = sorted(current, key=lambda r: self.key(r, holds_kv_blocks))
        if ordered == current:
            return
        # Drop the whole queue in one pass, then re-insert in the new order
        # (works through the tallied queue wrapper too).
        queue.remove_requests(current)
        for request in reversed(ordered):
            queue.prepend_request(request)

    def goes_first(
        self,
        head: Request,
        head_holds_kv: bool,
        other: Request,
        other_holds_kv: bool,
    ) -> bool:
        """Whether ``head`` ranks before ``other``."""
        return self.key(head, head_holds_kv) < self.key(other, other_holds_kv)


class HRRNAdmissionOrder(AdmissionOrder):
    """Highest response ratio next, with a maximum wait."""

    # The service of a request is floored at this many tokens, so tiny
    # prompts do not overtake by a ratio driven by their size alone.
    MIN_SERVICE_TOKENS: ClassVar[int] = 512

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.max_wait_s = self.scheduler_config.prefill_admission_max_wait_s

    def key(self, request: Request, holds_kv_blocks: bool) -> tuple:
        wait = max(0.0, self.now - request.arrival_time)
        if wait >= self.max_wait_s:
            return (0, request.arrival_time, 0.0)
        left = self.prompt_left(request, holds_kv_blocks)
        return (
            1,
            -wait / max(left, self.MIN_SERVICE_TOKENS),
            request.arrival_time,
        )


class ShortestPrefillFirstAdmissionOrder(AdmissionOrder):
    """Shortest remaining prompt first, with a starvation guard counted in
    scheduled tokens."""

    ranks_kv_holding: ClassVar[bool] = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.guard_tokens = self.scheduler_config.prefill_admission_spf_guard_tokens
        # Tokens scheduled so far, and that count when each request was first
        # ranked.
        self._processed = 0
        self._marks: dict[str, int] = {}

    def key(self, request: Request, holds_kv_blocks: bool) -> tuple:
        mark = self._marks.setdefault(request.request_id, self._processed)
        if self._processed - mark >= self.guard_tokens:
            return (0, request.arrival_time, 0.0)
        left = self.prompt_left(request, holds_kv_blocks)
        return (1, float(max(left, 1)), request.arrival_time)

    def on_step(self, num_scheduled_tokens: int) -> None:
        self._processed += num_scheduled_tokens

    def forget(self, request_id: str) -> None:
        super().forget(request_id)
        self._marks.pop(request_id, None)


ADMISSION_ORDERS: dict[str, type[AdmissionOrder]] = {
    "hrrn": HRRNAdmissionOrder,
    "spf": ShortestPrefillFirstAdmissionOrder,
}


def create_admission_order(
    scheduler_config: SchedulerConfig,
    connector: KVConnectorBase_V1 | None,
) -> AdmissionOrder | None:
    """The configured admission order, or None for arrival order."""
    name = scheduler_config.prefill_admission
    if name == "fcfs":
        return None
    try:
        cls = ADMISSION_ORDERS[name]
    except KeyError:
        raise ValueError(f"Unknown prefill_admission {name!r}") from None
    return cls(scheduler_config, connector)
