# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache room for a waiting request of a higher priority, and steps without the
prefills of a lower priority for its first tokens.

Admission alone decides what fits: one step refuses the request, and the next one
makes the room before it schedules anything. That step starts no request of a lower
priority and continues no prefill of one, which would take the room first.

Prefills are held back for one request at a time, the first in the order of service
whose first tokens are due. They keep what they have: a running slot, KV blocks and
perhaps a LoRA slot. So none is held while another request of that priority or a higher
one waits for a running slot or KV blocks, and none that has a LoRA slot while one waits
for such a slot. The request may also wait for something else that they have, such as
encoder cache, so after 16 steps in vain only every second step holds them back. A step
that holds nothing makes up for one in vain.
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


# Upper bound on waiting requests inspected per step; those behind are not seen.
_MAX_QUEUE_SCAN = 256
# Steps in vain before only every second step holds prefills back.
_MAX_IDLE_STEPS = 16


class PriorityAdmission:
    """Decides for each step of `scheduler` whom to preempt, keep out and hold back
    for a request of a higher priority."""

    def __init__(self, scheduler: "Scheduler") -> None:
        config = scheduler.scheduler_config
        self._scheduler = scheduler
        self._max_preemptions = config.max_priority_preemptions_per_step
        self._num_hold_tokens = config.priority_prefill_hold_tokens
        # The waiting request that the KV cache last had no room for, whether room is
        # yet to be made for it, its prefix cache hit, and how many free blocks it
        # takes.
        self._refused: Request | None = None
        self._is_room_due = False
        self._hit = scheduler.kv_cache_manager.empty_kv_cache_blocks
        self._num_blocks_needed = 0
        # The lowest priority that this step admits.
        self._lowest_priority: float = math.inf
        # The priority for whose first tokens this step holds prefills back, and the
        # highest one that waits for a LoRA slot.
        self._hold_priority: float = math.inf
        self._lora_priority: float = math.inf
        # The request that the last such step held them back for, its progress then,
        # and how many such steps in vain are not made up for.
        self._leader: Request | None = None
        self._leader_progress: int | None = None
        self._num_idle_steps = 0

    @classmethod
    def create(cls, scheduler: "Scheduler") -> "PriorityAdmission | None":
        """None when disabled."""
        config = scheduler.scheduler_config
        if (
            not config.max_priority_preemptions_per_step
            and not config.priority_prefill_hold_tokens
        ):
            return None
        return cls(scheduler)

    def start_step(self, defer_prefills: bool, timestamp: float) -> None:
        """Hold prefills back and make room. A throttled or paused step does neither."""
        self._lowest_priority = self._hold_priority = self._lora_priority = math.inf
        if defer_prefills or self._scheduler._pause_state != PauseState.UNPAUSED:
            return
        if self._num_hold_tokens:
            self._hold_prefills()
        self._make_room(timestamp)
        if self._lowest_priority == self._hold_priority == math.inf:
            self._num_idle_steps = max(self._num_idle_steps - 1, 0)

    def keeps_out(self, request: Request) -> bool:
        """Whether the waiting `request` sits this step out."""
        return request.priority > self._lowest_priority

    def holds_back(self, request: Request, num_computed_tokens: int = 0) -> bool:
        """Whether the prefill of the waiting `request` sits out the first tokens of
        another."""
        return (
            request.priority > self._hold_priority
            # With one token left it samples, like a decode.
            and num_computed_tokens < request.num_tokens - 1
            # Nothing frees its KV blocks before it starts, and the other may need them.
            and not self._scheduler._holds_kv_blocks(request)
        )

    def is_held(self, request: Request) -> bool:
        """Whether the prefill of the running `request` sits this step out."""
        # With one token left it samples, like a decode.
        num_tokens_left = request.num_tokens - request.num_computed_tokens
        lowest_priority = min(self._lowest_priority, self._hold_priority)
        if request.lora_request and self._lora_priority <= self._hold_priority:
            # It keeps a LoRA slot that another waits for.
            lowest_priority = self._lowest_priority
        return num_tokens_left > 1 and request.priority > lowest_priority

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
        self._is_room_due = True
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
        request = self._refused
        if request is None or request.status not in (
            RequestStatus.WAITING,
            RequestStatus.PREEMPTED,
        ):
            # It has started since, or is finished.
            self._refused = None
            return
        # One that is held back gets its room later.
        if not self._is_room_due or self.holds_back(request):
            return
        self._is_room_due = False
        if sched.connector is not None and sched.connector.has_pending_block_frees():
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

    def _hold_prefills(self) -> None:
        """Hold prefills back for the leader, unless too many steps did so in vain."""
        leader = self._leader
        if leader is not None and leader.num_computed_tokens == self._leader_progress:
            self._num_idle_steps += 1
        leader = self._find_leader() if self._num_idle_steps < _MAX_IDLE_STEPS else None
        self._leader = leader
        if leader is not None:
            # A step in flight is progress, too.
            self._leader_progress = (
                None if leader.num_in_flight_tokens else leader.num_computed_tokens
            )
            self._hold_priority = leader.priority

    def _is_due(self, request: Request) -> bool:
        """Whether the first tokens of `request` are due. A step in flight counts as
        one token."""
        num_tokens = request.num_output_tokens + request.num_output_placeholder_steps
        return num_tokens < self._num_hold_tokens

    def _find_leader(self) -> Request | None:
        """The first request in the order of service whose first tokens are due: one
        that runs or the first waiting one that can start. None if one of its priority
        or a higher one waits for a running slot or KV blocks. Notes the highest
        priority that waits for a LoRA slot."""
        sched = self._scheduler
        leader = min(filter(self._is_due, sched.running), default=None)
        num_running = len(sched.running) + sched.num_waiting_for_streaming_input
        is_slot_free = num_running < sched.max_num_active_reqs
        if leader is None and not is_slot_free:
            return None
        waiting = heapq.merge(
            sched.kv_holding_waiting, sched.waiting, sched.async_kv_waiting
        )
        head = itertools.islice(waiting, _MAX_QUEUE_SCAN)
        loras = {r.lora_request.lora_int_id for r in sched.running if r.lora_request}
        max_loras = sched.lora_config.max_loras if sched.lora_config else math.inf
        for first in filter(sched._can_start_waiting, head):
            lora = first.lora_request
            if lora is None or lora.lora_int_id in loras or len(loras) < max_loras:
                break
            self._lora_priority = min(self._lora_priority, first.priority)
        else:
            return leader
        num_free_blocks = sched.kv_cache_manager.get_num_free_blocks()
        has_room = (
            first is not self._refused or num_free_blocks >= self._num_blocks_needed
        )
        if not is_slot_free or not has_room:
            return leader if leader and leader.priority < first.priority else None
        if not self._is_due(first):
            return leader
        return first if leader is None else min(leader, first)
