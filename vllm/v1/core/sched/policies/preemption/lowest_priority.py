# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence

from vllm.v1.core.sched.policies.preemption.interface import PreemptionPolicy
from vllm.v1.core.sched.policies.registry import register_preemption_policy
from vllm.v1.request import Request


@register_preemption_policy
class LowestPriorityPreemptionPolicy(PreemptionPolicy):
    """Preempt the least important running request."""

    name = "lowest_priority"

    def select_victim(self, running: Sequence[Request]) -> Request:
        return max(
            running,
            key=lambda request: (request.priority, request.arrival_time),
        )
