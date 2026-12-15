# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.request_queue import (
    KeyedRequestQueue,
    RequestQueue,
    sort_among_slots,
)
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.config import SchedulerConfig
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.prefill_utils import WaitingPrefillEstimator


@dataclass(frozen=True)
class OrderingContext:
    """What an ordering may read. It gets no reference to the scheduler."""

    scheduler_config: "SchedulerConfig"
    kv_cache_manager: "KVCacheManager"
    prefill_estimator: "WaitingPrefillEstimator"
    enable_prefix_caching: bool


class Ordering:
    """Which request goes first, of those the scheduler could serve: the order
    waiting requests are admitted in, the order running prefill chunks take
    the token budget in, and the running request preempted when the KV cache
    is exhausted.

    A scheduling policy (`--scheduling-policy`) is a subclass. It returns keys
    and choices; the scheduler owns the queues and applies them. Whether and
    when a request may run stays with the scheduler.
    """

    refreshes_queues: bool = False
    """Whether `refresh_queues` does anything."""
    reorder_running_prefills: bool = False
    """Whether running prefill chunks take the token budget in `key` order,
    rather than the order they were admitted in."""

    def __init__(self, context: OrderingContext) -> None:
        self.context = context

    def key(self, request: Request) -> Any:
        """The request with the smallest key is admitted first.

        May read the clock and the request's state, so it can change while the
        request is queued. The scheduler also calls it outside the queues: to
        decide between the heads of two waiting queues, to sort running prefill
        chunks, and to estimate the order prefills run in. A queue that does
        not sort by `key` must still hand out requests in an order consistent
        with it."""
        return (request.arrival_time,)

    def create_queue(self) -> RequestQueue:
        """A waiting queue that hands out requests in `key` order."""
        return KeyedRequestQueue(self.key)

    def refresh_queues(
        self,
        waiting: RequestQueue,
        async_kv_waiting: RequestQueue,
        kv_holding_waiting: RequestQueue,
    ) -> None:
        """Update the queues' order for state no event reports. Called before
        the waiting queues are scanned, on steps that can admit a prefill."""
        return

    def sort_running_prefills(
        self, running: list[Request], prefills: Collection[Request]
    ) -> None:
        """Sort those of `running` in `prefills` by `key` among the positions
        they hold. The others keep theirs."""
        reordered = sort_among_slots(
            running, lambda r: self.key(r) if r in prefills else None
        )
        if reordered is not None:
            running[:] = reordered

    def pick_victim(self, running: list[Request]) -> Request:
        """The running request to preempt when the KV cache is exhausted."""
        return running[-1]
