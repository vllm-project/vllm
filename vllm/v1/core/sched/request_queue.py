# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import heapq
import itertools
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from enum import Enum
from typing import Any

from vllm.v1.metrics.iteration_workload import QueuedWorkloadTally
from vllm.v1.request import Request

_heappush = heapq.heappush
_heappop = heapq.heappop
_heapify = heapq.heapify


class SchedulingPolicy(Enum):
    """Enum for scheduling policies."""

    FCFS = "fcfs"
    PRIORITY = "priority"


class RequestQueue(ABC):
    """Abstract base class for request queues."""

    @abstractmethod
    def add_request(self, request: Request) -> None:
        """Add a request to the queue according to the policy."""
        pass

    @abstractmethod
    def pop_request(self) -> Request:
        """Pop a request from the queue according to the policy."""
        pass

    @abstractmethod
    def peek_request(self) -> Request:
        """Peek at the request at the front of the queue without removing it."""
        pass

    @abstractmethod
    def prepend_request(self, request: Request) -> None:
        """Prepend a request to the front of the queue."""
        pass

    @abstractmethod
    def prepend_requests(self, requests: Iterable[Request]) -> None:
        """Prepend all requests from another queue to the front of this
        queue."""
        pass

    @abstractmethod
    def remove_request(self, request: Request) -> None:
        """Remove a specific request from the queue."""
        pass

    @abstractmethod
    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests from the queue."""
        pass

    @abstractmethod
    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        pass

    @abstractmethod
    def __len__(self) -> int:
        """Get number of requests in queue."""
        pass

    @abstractmethod
    def __iter__(self) -> Iterator[Request]:
        """Iterate over the queue according to the policy."""
        pass


class FCFSRequestQueue(deque[Request], RequestQueue):
    """A first-come-first-served queue that supports deque operations."""

    def add_request(self, request: Request) -> None:
        """Add a request to the queue according to FCFS policy."""
        self.append(request)

    def pop_request(self) -> Request:
        """Pop a request from the queue according to FCFS policy."""
        return self.popleft()

    def peek_request(self) -> Request:
        """Peek at the next request in the queue without removing it."""
        if not self:
            raise IndexError("peek from an empty queue")
        return self[0]

    def prepend_request(self, request: Request) -> None:
        """Prepend a request to the front of the queue."""
        self.appendleft(request)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        """Prepend all requests from another queue to the front of this
        queue.

        Note: The requests will be prepended in reverse order of their
        appearance in the `requests` queue.
        """
        self.extendleft(requests)

    def remove_request(self, request: Request) -> None:
        """Remove a specific request from the queue."""
        self.remove(request)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests from the queue."""
        requests_to_remove = set(requests)
        filtered_requests = [req for req in self if req not in requests_to_remove]
        # deque does not support in-place filtering, so we need to clear
        # and extend
        self.clear()
        self.extend(filtered_requests)

    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        return len(self) > 0

    def __len__(self) -> int:
        """Get number of requests in queue."""
        return super().__len__()

    def __iter__(self) -> Iterator[Request]:
        """Iterate over the queue according to FCFS policy."""
        return super().__iter__()


def make_priority_key_fn(
    aging_time: float | None = None,
    *,
    include_request_id: bool = True,
) -> Callable[[Request], tuple[Any, ...]]:
    """Build a request sort-key function for priority ordering.

    Smaller keys correspond to higher scheduling priority. When `aging_time`
    is set (`> 0`), waiting `aging_time` seconds boosts effective priority by
    1 unit (`effective_priority(t) = priority - (t - arrival_time) /
    aging_time`), which reduces to the time-invariant virtual deadline
    `arrival_time + aging_time * priority`.

    Args:
        aging_time: Seconds of wait time per unit of priority boost, or `None`
            for strict static priority ordering.
        include_request_id: Include `request.request_id` as a tie-breaker.

    Returns:
        A callable mapping a `Request` to a comparable tuple key.

    """
    if aging_time is not None:
        if aging_time <= 0:
            raise ValueError(f"aging_time must be > 0, got {aging_time}")
        if include_request_id:
            return lambda r: (
                r.arrival_time + aging_time * r.priority,
                r.arrival_time,
                r.priority,
                r.request_id,
            )
        return lambda r: (
            r.arrival_time + aging_time * r.priority,
            r.arrival_time,
            r.priority,
        )
    if include_request_id:
        return lambda r: (r.priority, r.arrival_time, r.request_id)
    return lambda r: (r.priority, r.arrival_time)


class PriorityRequestQueue(RequestQueue):
    """A priority queue backed by a C-tuple binary min-heap.

    Requests with a smaller `priority` value are processed first, breaking ties
    by earlier `arrival_time` and `request_id`.

    When `aging_time` (`> 0`) is configured, each `aging_time` seconds of wait
    time boosts a request's effective priority by 1 unit to prevent starvation
    of lower-priority requests. Comparing two requests at any time `t` cancels
    `t` out (`arrival_time + aging_time * priority`), so aging requires zero
    per-step recomputation or heap re-sorting.
    """

    def __init__(self, aging_time: float | None = None) -> None:
        if aging_time is not None and aging_time <= 0:
            raise ValueError(f"aging_time must be > 0, got {aging_time}")
        self._aging_time = aging_time
        self._heap: list[tuple[Any, ...]] = []
        self._counter = itertools.count()
        self._next_seq = self._counter.__next__

    def add_request(self, request: Request) -> None:
        """Add a request to the queue according to priority policy."""
        aging_time = self._aging_time
        if aging_time is None:
            entry: tuple[Any, ...] = (
                request.priority,
                request.arrival_time,
                request.request_id,
                self._next_seq(),
                request,
            )
        else:
            arrival_time = request.arrival_time
            priority = request.priority
            entry = (
                arrival_time + aging_time * priority,
                arrival_time,
                priority,
                request.request_id,
                self._next_seq(),
                request,
            )
        _heappush(self._heap, entry)

    def pop_request(self) -> Request:
        """Pop a request from the queue according to priority policy."""
        if not self._heap:
            raise IndexError("pop from empty heap")
        return _heappop(self._heap)[-1]

    def peek_request(self) -> Request:
        """Peek at the next request in the queue without removing it."""
        if not self._heap:
            raise IndexError("peek from empty heap")
        return self._heap[0][-1]

    def prepend_request(self, request: Request) -> None:
        """Add a request to the queue according to priority policy.

        Note: In a priority queue, there is no concept of prepending to the
        front. Requests are ordered by priority key."""
        self.add_request(request)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        """Add all requests from another queue according to priority policy.

        Note: In a priority queue, there is no concept of prepending to the
        front. Requests are ordered by priority key."""
        heap = self._heap
        next_seq = self._next_seq
        aging_time = self._aging_time
        if aging_time is None:
            new_entries: list[tuple[Any, ...]] = [
                (r.priority, r.arrival_time, r.request_id, next_seq(), r)
                for r in requests
            ]
        else:
            new_entries = [
                (
                    r.arrival_time + aging_time * r.priority,
                    r.arrival_time,
                    r.priority,
                    r.request_id,
                    next_seq(),
                    r,
                )
                for r in requests
            ]
        if not new_entries:
            return
        if len(new_entries) == 1:
            _heappush(heap, new_entries[0])
        elif not heap or len(new_entries) >= len(heap):
            heap.extend(new_entries)
            _heapify(heap)
        else:
            for entry in new_entries:
                _heappush(heap, entry)

    def remove_request(self, request: Request) -> None:
        """Remove a specific request from the queue."""
        heap = self._heap
        for idx, entry in enumerate(heap):
            if entry[-1] == request:
                if idx == 0:
                    _heappop(heap)
                elif idx == len(heap) - 1:
                    heap.pop()
                else:
                    heap[idx] = heap.pop()
                    _heapify(heap)
                return
        raise ValueError("PriorityRequestQueue.remove_request(x): x not in queue")

    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests from the queue."""
        requests_to_remove = requests if isinstance(requests, set) else set(requests)
        if not requests_to_remove or not self._heap:
            return
        old_len = len(self._heap)
        self._heap = [
            entry for entry in self._heap if entry[-1] not in requests_to_remove
        ]
        if len(self._heap) < old_len:
            _heapify(self._heap)

    def __contains__(self, request: object) -> bool:
        """Check whether `request` is present without sorting the heap."""
        return any(entry[-1] == request for entry in self._heap)

    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        return bool(self._heap)

    def __len__(self) -> int:
        """Get number of requests in queue."""
        return len(self._heap)

    def __iter__(self) -> Iterator[Request]:
        """Iterate over the queue according to priority policy."""
        heap_copy = self._heap.copy()
        while heap_copy:
            yield _heappop(heap_copy)[-1]


class TalliedRequestQueue(RequestQueue):
    """A queue that reports the requests entering and leaving it to a tally."""

    def __init__(self, queue: RequestQueue, tally: QueuedWorkloadTally) -> None:
        self._queue = queue
        self._tally = tally

    def add_request(self, request: Request) -> None:
        self._queue.add_request(request)
        self._tally.add(self, request)

    def pop_request(self) -> Request:
        request = self._queue.pop_request()
        self._tally.discard(self, request)
        return request

    def peek_request(self) -> Request:
        return self._queue.peek_request()

    def prepend_request(self, request: Request) -> None:
        self._queue.prepend_request(request)
        self._tally.add(self, request)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        requests = list(requests)
        self._queue.prepend_requests(requests)
        for request in requests:
            self._tally.add(self, request)

    def remove_request(self, request: Request) -> None:
        self._queue.remove_request(request)
        self._tally.discard(self, request)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        requests = set(requests)
        self._queue.remove_requests(requests)
        for request in requests:
            self._tally.discard(self, request)

    def __contains__(self, request: Request) -> bool:
        return request in self._queue

    def __bool__(self) -> bool:
        return bool(self._queue)

    def __len__(self) -> int:
        return len(self._queue)

    def __iter__(self) -> Iterator[Request]:
        return iter(self._queue)


def create_request_queue(
    policy: SchedulingPolicy,
    tally: QueuedWorkloadTally | None = None,
    priority_aging_time: float | None = None,
) -> RequestQueue:
    """Create request queue based on scheduling policy.

    With a tally, the queue reports the requests entering and leaving it.
    """
    queue: RequestQueue
    if policy == SchedulingPolicy.PRIORITY:
        queue = PriorityRequestQueue(aging_time=priority_aging_time)
    elif policy == SchedulingPolicy.FCFS:
        queue = FCFSRequestQueue()
    else:
        raise ValueError(f"Unknown scheduling policy: {policy}")
    return queue if tally is None else TalliedRequestQueue(queue, tally)
