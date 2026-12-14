# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Queue ordering for the "shortest_prefill_first" scheduling policy."""

import time
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from vllm.v1.core.sched.request_queue import (
    RequestQueue,
    sort_among_slots,
    sort_queue_head,
)
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorBase_V1
    from vllm.v1.core.kv_cache_manager import KVCacheManager

# Waiting requests considered per queue and step.
WAITING_WINDOW = 64

SortKey = tuple[int, float] | tuple[int, int, float]


class ShortestPrefillFirst:
    """Sorts the scheduler's queues by prompt tokens left to prefill, shortest
    first, before each step.

    - running: prefill chunks, by tokens not yet computed. Decodes keep their
      positions.
    - kv_holding_waiting: by tokens not yet computed.
    - the first `WAITING_WINDOW` of waiting and async_kv_waiting: requests in
      the WAITING status, by tokens not covered by their prefix hit. The hit is
      known from the scheduler's last lookup for the request (local plus
      connector), or from probing the local prefix cache plus, with a
      connector, its `lookahead_num_new_matched_tokens`. Requests whose hit is
      not known, and blocked or preempted requests, keep their positions.

    Sorted requests are only permuted among the positions they already hold.
    Ties go to the earlier arrival. A request waiting longer than `max_wait`
    seconds since arrival goes ahead of all others it is sorted with, and
    such requests keep arrival order among themselves.
    """

    def __init__(
        self,
        kv_cache_manager: "KVCacheManager",
        connector: "KVConnectorBase_V1 | None",
        block_size: int,
        max_wait: float,
    ) -> None:
        self.kv_cache_manager = kv_cache_manager
        self.connector = connector
        self.block_size = block_size
        self.max_wait = max_wait
        # request -> (num_tokens when looked up, prefix hit tokens)
        self._hits: WeakKeyDictionary[Request, tuple[int, int]] = WeakKeyDictionary()

    def record_hit(self, request: Request, num_hit_tokens: int) -> None:
        """Record the prefix hit (local plus external) of a lookup."""
        self._hits[request] = (request.num_tokens, num_hit_tokens)

    def _known_hit(self, request: Request) -> int | None:
        hit = self._hits.get(request)
        if hit is not None and hit[0] == request.num_tokens:
            return hit[1]
        num_cached = self.kv_cache_manager.get_num_cached_tokens(request)
        if self.connector is not None and not request.skip_reading_external_kv:
            # Block-aligned, as admission presents the local hit.
            num_cached -= num_cached % self.block_size
            num_external = self.connector.lookahead_num_new_matched_tokens(
                request, num_cached, may_start_lookup=True
            )
            if num_external is None:
                return None
            num_cached += num_external
        self.record_hit(request, num_cached)
        return num_cached

    def _key(self, request: Request, remaining: int, now: float) -> SortKey:
        if self.max_wait and now - request.arrival_time >= self.max_wait:
            return (0, request.arrival_time)
        return (1, remaining, request.arrival_time)

    def _running_key(self, request: Request, now: float) -> SortKey | None:
        if not request.is_prefill_chunk:
            return None
        return self._key(request, request.num_tokens - request.num_computed_tokens, now)

    def _holding_key(self, request: Request, now: float) -> SortKey:
        return self._key(request, request.num_tokens - request.num_computed_tokens, now)

    def _waiting_key(self, request: Request, now: float) -> SortKey | None:
        if request.status != RequestStatus.WAITING or request.num_computed_tokens:
            return None
        hit = self._known_hit(request)
        if hit is None:
            return None
        # A full hit still computes the last token.
        remaining = request.num_tokens - min(hit, request.num_tokens - 1)
        return self._key(request, remaining, now)

    def reorder(
        self,
        running: list[Request],
        kv_holding_waiting: RequestQueue,
        waiting_queues: tuple[RequestQueue, ...],
    ) -> None:
        now = time.time()
        reordered = sort_among_slots(running, lambda r: self._running_key(r, now))
        if reordered is not None:
            running[:] = reordered
        sort_queue_head(kv_holding_waiting, None, lambda r: self._holding_key(r, now))
        for queue in waiting_queues:
            sort_queue_head(queue, WAITING_WINDOW, lambda r: self._waiting_key(r, now))
