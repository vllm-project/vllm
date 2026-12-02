# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request ordering for the "shortest_prefill_first" scheduling policy.

Before each step, requests whose remaining prefill length is known are sorted
by it, shortest first, within each queue:

- running: prefill chunks, by prompt tokens not yet computed.
- kv_holding_waiting: by tokens not yet computed (their external hit is final).
- waiting / async_kv_waiting: requests whose external (KV connector) lookup has
  finished, by prompt tokens not in that hit. A hit of 0 is known.

A request whose remaining length is unknown (no or unfinished external lookup,
external reads skipped, or a decode) keeps its exact position: known requests
are only permuted among the positions they already hold, and ties keep their
current order. Only the order changes; budgets, chunking, lookups, loads,
allocation and preemption follow the scheduler unchanged by default, so the
preemption victim (the last running request) has the most prefill left.
An optional estimator supplies bounded read-only hints for fresh requests;
the scheduler may then explicitly request a shared admission reservation.
"""

from collections.abc import Callable, Iterable, MutableSequence
from itertools import islice
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorBase_V1

logger = init_logger(__name__)

# Waiting-queue entries considered per step.
WINDOW = 64


def _sorted_slots(
    requests: list[Request], key: Callable[[Request], int | None]
) -> list[Request] | None:
    """Return `requests` with the known-key ones sorted (stably, ascending)
    among their own positions, or None if the order does not change."""
    slots = []
    keys = []
    for i, request in enumerate(requests):
        k = key(request)
        if k is not None:
            slots.append(i)
            keys.append(k)
    if len(slots) < 2:
        return None
    order = sorted(range(len(slots)), key=keys.__getitem__)
    if order == list(range(len(slots))):
        return None
    reordered = list(requests)
    for slot, src in zip(slots, order):
        reordered[slot] = requests[slots[src]]
    return reordered


class ShortestPrefillFirstOrder:
    """Sorts the scheduler's queues by known remaining prefill tokens."""

    def __init__(
        self,
        connector: "KVConnectorBase_V1 | None" = None,
        estimate_remaining: Callable[[Request], int | None] | None = None,
    ) -> None:
        self.connector = connector
        self.estimate_remaining = estimate_remaining
        self._waiting_estimates: dict[str, int | None] = {}
        logger.info("Shortest-prefill-first ordering ACTIVE (window=%d)", WINDOW)

    @staticmethod
    def _running_key(request: Request) -> int | None:
        remaining = request.num_prompt_tokens - request.num_computed_tokens
        return remaining if remaining > 0 else None

    @staticmethod
    def _holding_key(request: Request) -> int:
        return request.num_tokens - request.num_computed_tokens

    def _waiting_key(self, request: Request) -> int | None:
        if self.estimate_remaining is not None:
            if request.request_id not in self._waiting_estimates:
                self._waiting_estimates[request.request_id] = self.estimate_remaining(
                    request
                )
            return self._waiting_estimates[request.request_id]
        if self.connector is None or request.skip_reading_external_kv:
            return None
        if request.num_computed_tokens:
            return request.num_tokens - request.num_computed_tokens
        hit = self.connector.get_known_num_matched_tokens(request)
        if hit is None:
            return None
        return request.num_tokens - min(hit, request.num_tokens - 1)

    @staticmethod
    def _sort_list(requests: MutableSequence[Request], key) -> None:
        reordered = _sorted_slots(list(requests), key)
        if reordered is not None:
            requests[:] = reordered

    @staticmethod
    def _sort_queue(queue: FCFSRequestQueue, key, window: int | None) -> None:
        head = list(queue if window is None else islice(queue, window))
        reordered = _sorted_slots(head, key)
        if reordered is None:
            return
        # Drop the head in one pass and re-insert it in the new order.
        queue.remove_requests(head)
        queue.prepend_requests(reversed(reordered))

    def reorder(
        self,
        running: list[Request],
        kv_holding_waiting: FCFSRequestQueue,
        waiting_queues: tuple[FCFSRequestQueue, ...],
    ) -> None:
        self._waiting_estimates.clear()
        self._sort_list(running, self._running_key)
        if len(kv_holding_waiting) > 1:
            self._sort_queue(kv_holding_waiting, self._holding_key, None)
        for queue in waiting_queues:
            if len(queue) > 1:
                self._sort_queue(queue, self._waiting_key, WINDOW)

    def admission_reserve(
        self,
        running: list[Request],
        waiting_queues: tuple[Iterable[Request], ...],
        budget: int,
        alignment: int,
        available_slots: int,
    ) -> tuple[int, int]:
        """Reserve once across running prefills, not again for each request.

        The returned shortest work excludes loading/blocked requests. A full
        aligned chunk remains available for progress by a longer prefill.
        """
        if (
            self.estimate_remaining is None
            or budget < 2 * alignment
            or available_slots <= 0
        ):
            return 0, 0
        longest = max((self._running_key(r) or 0 for r in running), default=0)
        work = []
        for queue in waiting_queues:
            for request in islice(queue, WINDOW):
                if request.status not in (
                    RequestStatus.WAITING,
                    RequestStatus.PREEMPTED,
                ):
                    continue
                remaining = self._waiting_key(request)
                if remaining is not None and 0 < remaining < longest:
                    work.append(remaining)
        work.sort()
        reserved = 0
        for remaining in work[:available_slots]:
            charge = -(-remaining // alignment) * alignment
            if reserved + charge > budget - alignment:
                break
            reserved += charge
        return reserved, work[0] if reserved else 0
