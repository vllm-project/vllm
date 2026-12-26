# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.core.sched.policies.queue_sort.interface import QueueSortPolicy
from vllm.v1.core.sched.policies.registry import register_queue_sort_policy
from vllm.v1.core.sched.request_queue import PriorityRequestQueue
from vllm.v1.request import Request


@register_queue_sort_policy
class PriorityQueueSortPolicy(QueueSortPolicy):
    """Lower priority value first, then earlier arrival (then request ID)."""

    name = "priority"

    def create_request_queue(self) -> PriorityRequestQueue:
        return PriorityRequestQueue()

    def comes_before(self, left: Request, right: Request) -> bool:
        return left < right
