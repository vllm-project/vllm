# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.request_queue import KeyedRequestQueue, RequestQueue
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
    waiting requests are admitted and running prefill chunks scheduled in, and
    the running request preempted when the KV cache is exhausted.

    A scheduling policy (`--scheduling-policy`) is a subclass. It returns keys
    and choices; the scheduler owns the queues and applies them. Whether and
    when a request may run stays with the scheduler.
    """

    refreshes_queues: bool = False
    """Whether `refresh_queues` does anything."""
    running_prefills_first: bool = False
    """Whether every running prefill chunk takes the token budget before any
    waiting request. Otherwise `chunk_goes_first` decides between the next
    chunk and the next waiting request. Running decodes go before both."""
    connector_lookahead: int = 0
    """With a KV connector: on steps that can admit a prefill, before
    `refresh_queues`, the scheduler asks the connector for the hits of up to
    this many waiting requests, earliest arrival first, whose hit
    `prefill_estimator` still awaits (`awaits_lookup`), and records the hits
    the connector already knows (`KVConnectorBase_V1.
    lookahead_num_new_matched_tokens`)."""

    def __init__(self, context: OrderingContext) -> None:
        self.context = context

    def key(self, request: Request) -> Any:
        """The request with the smallest key is admitted first.

        May read the clock and the request's state, so it can change while the
        request is queued. The scheduler also calls it outside the queues, to
        decide between the heads of two waiting queues and to estimate the
        order waiting requests are admitted in. A queue that does not sort by
        `key` must still hand out requests in an order consistent with it."""
        return (request.arrival_time,)

    def chunk_goes_first(self, chunk: Request, request: Request) -> bool:
        """Whether a running prefill chunk takes the token budget before the
        waiting request next to be admitted. Not called if
        `running_prefills_first`."""
        return self.key(chunk) <= self.key(request)

    def create_queue(self) -> RequestQueue:
        """A queue that hands out requests in `key` order. The scheduler
        creates one for each of its waiting queues and one for the running
        prefill chunks."""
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
