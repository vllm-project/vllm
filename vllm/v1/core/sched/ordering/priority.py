# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

from vllm.v1.core.sched.ordering.base import KeyChanges, Ordering
from vllm.v1.request import Request


class PriorityOrdering(Ordering):  # unref: ignore[unused-class]
    """Smaller `priority` first, earlier arrival breaking ties. Preempts the
    running request that would be admitted last."""

    # A streaming session's arrival time moves with each input chunk.
    key_changes = KeyChanges.ON_EVENT

    def key(self, request: Request) -> Any:
        return (request.priority, request.arrival_time, request.request_id)

    def pick_victim(self, running: list[Request]) -> Request:
        return max(running, key=lambda r: (r.priority, r.arrival_time))
