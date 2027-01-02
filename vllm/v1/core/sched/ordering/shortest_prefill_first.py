# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import heapq
import time
import weakref
from collections.abc import Callable
from typing import Any

from vllm.v1.core.sched.ordering.base import Ordering, OrderingContext
from vllm.v1.core.sched.request_queue import KeyedRequestQueue, RequestQueue
from vllm.v1.request import Request

# Requests at the head of each queue re-sorted per step for a changed prefix hit.
REFRESH_TOP_K = 64
# Heap entries a refresh visits to find them, removed requests' included.
REFRESH_MAX_VISITS = 4 * REFRESH_TOP_K


class _Queue(KeyedRequestQueue):
    """A keyed queue whose `refresh` re-sorts the requests whose key moved
    with no `rekey`: those that have now waited `max_wait` seconds, and any of
    the first `REFRESH_TOP_K` whose key differs from the one they hold. The
    entries of removed requests still in the heap count toward
    `REFRESH_MAX_VISITS`, so a refresh may reach fewer."""

    def __init__(self, key: Callable[[Request], Any], max_wait: float) -> None:
        super().__init__(key)
        self._max_wait = max_wait
        # Heap of (arrival time, seq, request) of the requests arrived after
        # `_refreshed_to`, live while the request's entry has that seq. It is
        # trimmed only as requests are added, so it must not keep them alive.
        self._by_arrival: list[tuple[float, int, weakref.ref[Request]]] = []
        self._refreshed_to = float("-inf")

    def add_request(self, request: Request) -> None:
        super().add_request(request)
        if not self._max_wait:
            return
        entries = self._entries
        if len(self._by_arrival) > 2 * len(entries) + 16:
            # Drop the requests no longer queued; a sorted list is a heap.
            self._by_arrival = sorted(
                (r.arrival_time, seq, weakref.ref(r))
                for _, seq, r in entries.values()
                if r.arrival_time > self._refreshed_to
            )
        elif request.arrival_time > self._refreshed_to:
            heapq.heappush(
                self._by_arrival,
                (request.arrival_time, entries[request][1], weakref.ref(request)),
            )

    def refresh(self) -> None:
        # Requests to re-sort, each once.
        stale: dict[Request, None] = {}
        entries = self._entries
        if self._max_wait:
            self._refreshed_to = time.time() - self._max_wait
            by_arrival = self._by_arrival
            while by_arrival and by_arrival[0][0] <= self._refreshed_to:
                _, seq, ref = heapq.heappop(by_arrival)
                request = ref()
                if request is not None:
                    entry = entries.get(request)
                    if entry is not None and entry[1] == seq:
                        stale[request] = None
        heap = self._heap
        k = REFRESH_TOP_K
        visits = REFRESH_MAX_VISITS
        # Walk the heap from its root, smallest entry first.
        frontier = [(heap[0], 0)] if heap else []
        while frontier and k > 0 and visits > 0:
            visits -= 1
            entry, i = heapq.heappop(frontier)
            for child in range(2 * i + 1, min(2 * i + 3, len(heap))):
                heapq.heappush(frontier, (heap[child], child))
            request = entry[2]
            if entries.get(request) is entry:
                k -= 1
                if self._key(request) != entry[0]:
                    stale[request] = None
        for request in stale:
            self.rekey(request)


class ShortestPrefillFirstOrdering(Ordering):  # unref: ignore[unused-class]
    """Fewest prompt tokens left to prefill first, earlier arrival breaking
    ties: waiting requests and running prefill chunks in one order.

    What is left is the scheduler's estimate for a waiting request: its tokens
    not yet computed, or else not in the local prefix cache. A KV connector
    may hit more, which only a lookup tells: the hit of the request's last
    lookup counts, and requests not looked up yet go after the others, in
    arrival order, rather than be ranked by their local hit alone. The
    scheduler asks the connector ahead of admission for the hits of the first
    `REFRESH_TOP_K` of those (`connector_lookahead`).

    Requests that arrived more than `--shortest-prefill-first-max-wait`
    seconds ago go ahead of all others, in arrival order, except that a
    waiting one still goes ahead of a running prefill chunk only with fewer
    tokens left. A preempted request is ordered as any other. Preempts the
    last running request, as FCFS does.
    """

    refreshes_queues = True
    connector_lookahead = REFRESH_TOP_K

    def __init__(self, context: OrderingContext) -> None:
        super().__init__(context)
        self.max_wait = context.scheduler_config.shortest_prefill_first_max_wait
        self._estimator = context.prefill_estimator

    def key(self, request: Request) -> Any:
        if self.max_wait and time.time() - request.arrival_time >= self.max_wait:
            return (0, request.arrival_time)
        return self._prefill_key(request)

    def _prefill_key(self, request: Request) -> Any:
        if self._estimator.awaits_lookup(request):
            return (2, request.arrival_time)
        return (1, self._estimator.num_prefill_tokens(request), request.arrival_time)

    def chunk_goes_first(self, chunk: Request, request: Request) -> bool:
        """Having waited `max_wait` does not take a request past a chunk."""
        return self.key(chunk) <= self._prefill_key(request)

    def create_queue(self) -> RequestQueue:
        return _Queue(self.key, self.max_wait)

    def refresh_queues(
        self,
        waiting: RequestQueue,
        async_kv_waiting: RequestQueue,
        kv_holding_waiting: RequestQueue,
    ) -> None:
        for queue in (waiting, async_kv_waiting, kv_holding_waiting):
            queue.refresh()
