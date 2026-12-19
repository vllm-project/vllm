# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.core.sched.policies.queue_sort.interface import QueueSortPolicy
from vllm.v1.core.sched.policies.registry import register_queue_sort_policy
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.request import Request


@register_queue_sort_policy
class FcfsQueueSortPolicy(QueueSortPolicy):
    """Arrival order."""

    name = "fcfs"

    def create_request_queue(self) -> FCFSRequestQueue:
        return FCFSRequestQueue()

    def comes_before(self, left: Request, right: Request) -> bool:
        return left.arrival_time < right.arrival_time
