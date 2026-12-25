# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

from vllm.v1.core.sched.ordering.base import Ordering
from vllm.v1.request import Request


class PriorityOrdering(Ordering):  # unref: ignore[unused-class]
    """Smaller `priority` first, earlier arrival breaking ties, among waiting
    requests and running prefill chunks alike. Preempts the running request
    that would be admitted last."""

    def key(self, request: Request) -> Any:
        return (request.priority, request.arrival_time, request.request_id)

    def pick_victim(self, running: list[Request]) -> Request:
        return max(running, key=lambda r: (r.priority, r.arrival_time))
