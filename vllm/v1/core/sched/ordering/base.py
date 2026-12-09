# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.request_queue import KeyedRequestQueue, RequestQueue
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.config import SchedulerConfig
    from vllm.v1.core.kv_cache_manager import KVCacheManager


class KeyChanges(Enum):
    """When a queued request's `Ordering.key` can change."""

    NEVER = "never"
    """The key is fixed once the request is queued."""
    ON_EVENT = "on_event"
    """Only on an event the scheduler re-sorts the request for."""


@dataclass(frozen=True)
class OrderingContext:
    """What an ordering may read. It gets no reference to the scheduler."""

    scheduler_config: "SchedulerConfig"
    kv_cache_manager: "KVCacheManager"
    enable_prefix_caching: bool


class Ordering:
    """Which request goes first, of those the scheduler could serve: the order
    waiting requests are admitted in, and the running request preempted when
    the KV cache is exhausted.

    A scheduling policy (`--scheduling-policy`) is a subclass. It returns keys
    and choices; the scheduler owns the queues and applies them. Whether and
    when a request may run stays with the scheduler.
    """

    key_changes: KeyChanges = KeyChanges.NEVER
    refreshes_queues: bool = False
    """Whether `refresh_queues` does anything."""

    def __init__(self, context: OrderingContext) -> None:
        self.context = context

    def key(self, request: Request) -> Any:
        """The request with the smallest key is admitted first. Also decides
        between the heads of two waiting queues."""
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

    def pick_victim(self, running: list[Request]) -> Request:
        """The running request to preempt when the KV cache is exhausted."""
        return running[-1]
