# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache room for a waiting request of a higher priority.

Admission alone decides what fits: one step refuses the request, and the next one
makes the room before it schedules anything. That step starts no request of a lower
priority and continues no prefill of one, which would take the room first.
"""

import heapq
import itertools
import math
from collections import Counter
from typing import TYPE_CHECKING

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.scheduler import Scheduler


class PriorityAdmission:
    """Decides for each step of `scheduler` whom to preempt, and whom to keep out,
    for a waiting request of a higher priority."""

    def __init__(self, scheduler: "Scheduler") -> None:
        config = scheduler.scheduler_config
        self._scheduler = scheduler
        self._max_preemptions = config.max_priority_preemptions_per_step
        # The waiting request that the last step had no KV blocks for, its prefix cache
        # hit, and how many free blocks it takes.
        self._refused: Request | None = None
        self._hit = scheduler.kv_cache_manager.empty_kv_cache_blocks
        self._num_blocks_needed = 0
        # The lowest priority that this step admits.
        self._lowest_priority: float = math.inf

    @classmethod
    def create(cls, scheduler: "Scheduler") -> "PriorityAdmission | None":
        """None when disabled."""
        if not scheduler.scheduler_config.max_priority_preemptions_per_step:
            return None
        return cls(scheduler)

    def start_step(self, defer_prefills: bool, timestamp: float) -> None:
        """Make room. A step that admits no new request leaves this to the next."""
        self._lowest_priority = math.inf
        if defer_prefills or self._scheduler._pause_state != PauseState.UNPAUSED:
            return
        self._make_room(timestamp)

    def keeps_out(self, request: Request) -> bool:
        """Whether the waiting `request` sits this step out."""
        return request.priority > self._lowest_priority

    def is_held(self, request: Request) -> bool:
        """Whether the prefill of the running `request` sits this step out."""
        # With one token left it samples, like a decode.
        num_tokens_left = request.num_tokens - request.num_computed_tokens
        return num_tokens_left > 1 and request.priority > self._lowest_priority

    def on_refusal(self, request: Request, hit: "KVCacheBlocks") -> bool:
        """Note that the KV cache has no room for the waiting `request` beyond its
        prefix cache hit `hit`. Return whether the step goes on with those of a higher
        priority behind it."""
        manager = self._scheduler.kv_cache_manager
        if not manager.num_blocks_short:
            # It waits for its hit to be computed.
            return False
        self._num_blocks_needed = (
            manager.get_num_free_blocks() + manager.num_blocks_short
        )
        self._refused, self._hit = request, hit
        # A request that holds KV blocks is tried first, so one of a higher priority may
        # be behind it.
        queue = self._scheduler._next_waiting_queue(True)
        if not queue or queue.peek_request().priority >= request.priority:
            return False
        self._lowest_priority = request.priority - 1
        return True

    def _make_room(self, timestamp: float) -> None:
        """Preempt for the refused request, in the running loop's order, and keep the
        room for it."""
        sched = self._scheduler
        manager = sched.kv_cache_manager
        request, self._refused = self._refused, None
        if (
            request is None
            # A step without this may have started it.
            or request.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            or (
                sched.connector is not None
                and sched.connector.has_pending_block_frees()
            )
        ):
            return
        candidates = heapq.nlargest(
            self._max_preemptions,
            (
                req
                for req in sched.running
                if req.priority > request.priority
                and sched._connector_allows_preemption(req)
            ),
            key=lambda req: (req.priority, req.arrival_time),
        )
        num_blocks_short = self._num_blocks_needed - manager.get_num_free_blocks()
        tables = [
            # Deferred frees land once the steps in flight are processed.
            [blocks for _, blocks in sched.deferred_frees],
            *(manager.get_blocks(req.request_id).blocks for req in candidates),
        ]
        # Count what comes free only if all that they hold could be enough.
        num_blocks = sum(len(blocks) for table in tables for blocks in table)
        if num_blocks < num_blocks_short:
            return
        # A block comes free with its last holder. The request is one of its hit's.
        hit = itertools.chain.from_iterable(self._hit.blocks)
        num_refs = Counter(dict.fromkeys(map(id, hit), -1))
        for num_victims, table in enumerate(tables):
            for block in itertools.chain.from_iterable(table):
                num_refs[id(block)] += 1
                if (
                    num_refs[id(block)] == block.ref_cnt
                    and not block.is_null
                    # HiSparse's host blocks have a pool of their own.
                    and block.pool is not None
                    and block.pool() is manager.block_pool
                ):
                    num_blocks_short -= 1
            if num_blocks_short <= 0:
                victims = candidates[:num_victims]
                break
        else:
            return
        self._lowest_priority = request.priority
        for victim in victims:
            sched.running.remove(victim)
            sched._preempt_request(
                victim, timestamp, drop_stale_output=sched.requires_kv_delivery
            )
