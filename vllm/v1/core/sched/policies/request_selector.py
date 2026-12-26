# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections.abc import Sequence

from vllm.v1.core.sched.policies.filter.interface import FilterPolicy
from vllm.v1.core.sched.policies.score.interface import ScoreBinding
from vllm.v1.core.sched.request_queue import RequestQueue
from vllm.v1.request import Request


class RequestSelector:
    """Picks the next request from a queue the scheduler already chose.

    With no filters or scores, `next_request` returns the queue head.
    Otherwise it looks at a bounded window of that queue: every filter must
    allow the request, and scores reorder the survivors. `next_request` does
    not remove the request; `remove_request` does.
    """

    def __init__(
        self,
        filters: Sequence[FilterPolicy],
        scores: Sequence[ScoreBinding],
        candidate_window: int,
    ) -> None:
        if candidate_window < 1:
            raise ValueError(f"candidate_window must be >= 1, got {candidate_window}")
        self.filters = tuple(filters)
        self.scores = tuple(scores)
        self.candidate_window = candidate_window

    def next_request(self, queue: RequestQueue) -> Request | None:
        """Next request to try to admit from `queue`.

        No filters or scores: the queue head. Otherwise: the first
        `candidate_window` requests in queue order, filtered, then reordered
        by weighted score (ties keep that order). None means the queue is
        empty, or every candidate in the window was filtered out; those
        requests stay queued.
        """
        if not queue:
            return None
        if not self.filters and not self.scores:
            return queue.peek_request()
        window = queue.first_n(self.candidate_window)
        eligible: list[tuple[Request, int]] = []
        for position, request in enumerate(window):
            if all(policy.is_eligible(request, position) for policy in self.filters):
                eligible.append((request, position))
        if not eligible:
            return None
        if not self.scores:
            return eligible[0][0]
        request, _ = max(
            eligible,
            key=lambda item: self._total_score(item[0], item[1]),
        )
        return request

    def remove_request(self, queue: RequestQueue, request: Request | None) -> Request:
        """Pop the queue head, or remove `request` when it is not the head."""
        if request is None or queue.peek_request() is request:
            return queue.pop_request()
        queue.remove_request(request)
        return request

    def _total_score(self, request: Request, position: int) -> float:
        total = 0.0
        for binding in self.scores:
            total += binding.weighted_score(request, position)
            if not math.isfinite(total):
                raise ValueError(
                    "Scheduler score policies returned a non-finite total "
                    f"score for request {request.request_id!r}: {total}"
                )
        return total
