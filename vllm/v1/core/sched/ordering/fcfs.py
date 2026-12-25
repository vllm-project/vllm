# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.v1.core.sched.ordering.base import Ordering, OrderingContext
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    RequestQueue,
    sort_queue_head,
)
from vllm.v1.request import RequestStatus


class FCFSOrdering(Ordering):
    """First come, first served. Preempts the last-admitted running request,
    which resumes ahead of the waiting requests.

    With `--cache-aware-admission-window`, once KV cache usage reaches a
    threshold, moves the requests with the deepest cached prefix to the front
    of a window at the head of the waiting queue."""

    running_prefills_first = True

    def __init__(self, context: OrderingContext) -> None:
        super().__init__(context)
        self.window = context.scheduler_config.cache_aware_admission_window
        self.threshold = context.scheduler_config.cache_aware_admission_threshold
        # Cache-aware admission needs a prefix cache to consult.
        self.refreshes_queues = bool(self.window) and context.enable_prefix_caching

    def create_queue(self) -> RequestQueue:
        return FCFSRequestQueue()

    def refresh_queues(
        self,
        waiting: RequestQueue,
        async_kv_waiting: RequestQueue,
        kv_holding_waiting: RequestQueue,
    ) -> None:
        """Move waiting requests with a cached prefix to the front of the window.

        Reordering is confined to the slots held by plain waiting requests, so a
        request in a blocked status or one already partially computed keeps its
        exact position and nothing is moved past it. That keeps this a
        reordering among peers rather than a change in priority, and leaves the
        queue beyond the window untouched.
        """
        kv_cache_manager = self.context.kv_cache_manager
        if len(waiting) < 2 or kv_cache_manager.usage < self.threshold:
            return
        # Deepest cached prefix first, arrival order breaking ties.
        get_num_cached = kv_cache_manager.get_num_cached_tokens
        sort_queue_head(
            waiting,
            self.window,
            lambda r: (
                -get_num_cached(r)
                if r.status == RequestStatus.WAITING and not r.num_computed_tokens
                else None
            ),
        )
