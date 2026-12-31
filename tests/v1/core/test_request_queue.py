# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for FCFSRequestQueue.prepend_requests ordering."""

from unittest.mock import MagicMock

from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    PriorityRequestQueue,
    TalliedRequestQueue,
)
from vllm.v1.request import Request


def make_request(
    request_id: str,
    priority: int = 0,
    arrival_time: float = 0.0,
) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=[1],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        priority=priority,
        arrival_time=arrival_time,
    )


class TestFCFSRequestQueuePrependOrder:
    """prepend_requests must preserve FCFS order at the head of the queue."""

    def test_prepend_requests_preserves_order(self):
        """Requests prepended as [A, B, C] must appear as A, B, C at the
        front — not reversed as C, B, A."""
        queue = FCFSRequestQueue()
        existing = make_request("existing")
        queue.add_request(existing)

        a, b, c = make_request("A"), make_request("B"), make_request("C")
        queue.prepend_requests([a, b, c])

        result = [queue.pop_request() for _ in range(4)]
        assert [r.request_id for r in result] == ["A", "B", "C", "existing"], (
            "prepend_requests reversed FCFS order: "
            f"got {[r.request_id for r in result]}"
        )

    def test_prepend_single_request(self):
        """Single prepended request appears before existing items."""
        queue = FCFSRequestQueue()
        queue.add_request(make_request("existing"))
        queue.prepend_requests([make_request("A")])
        assert queue.pop_request().request_id == "A"

    def test_prepend_empty_list_is_noop(self):
        """Prepending an empty list leaves the queue unchanged."""
        queue = FCFSRequestQueue()
        queue.add_request(make_request("A"))
        queue.prepend_requests([])
        assert len(queue) == 1
        assert queue.pop_request().request_id == "A"

    def test_prepend_onto_empty_queue(self):
        """Prepending onto an empty queue preserves insertion order."""
        queue = FCFSRequestQueue()
        a, b, c = make_request("A"), make_request("B"), make_request("C")
        queue.prepend_requests([a, b, c])
        result = [queue.pop_request() for _ in range(3)]
        assert [r.request_id for r in result] == ["A", "B", "C"]


class TestPriorityRequestQueuePrepend:
    """PriorityRequestQueue.prepend_requests must respect heap ordering."""

    def test_prepend_requests_respects_priority(self):
        """prepend_requests re-inserts by priority, not insertion order."""
        queue = PriorityRequestQueue()
        high = make_request("high", priority=1, arrival_time=1.0)
        low = make_request("low", priority=10, arrival_time=2.0)
        queue.prepend_requests([low, high])
        assert queue.pop_request().request_id == "high"


class TestTalliedRequestQueuePrepend:
    """TalliedRequestQueue must report tally changes on prepend_requests."""

    def test_prepend_requests_calls_tally_add(self):
        inner = FCFSRequestQueue()
        tally = MagicMock()
        tallied = TalliedRequestQueue(inner, tally)
        tallied.prepend_requests([make_request("A"), make_request("B")])
        assert tally.add.call_count == 2

    def test_prepend_requests_preserves_order_through_tally(self):
        """Order preservation must hold end-to-end through TalliedRequestQueue."""
        inner = FCFSRequestQueue()
        tally = MagicMock()
        tallied = TalliedRequestQueue(inner, tally)
        tallied.add_request(make_request("existing"))
        a, b, c = make_request("A"), make_request("B"), make_request("C")
        tallied.prepend_requests([a, b, c])
        result = [tallied.pop_request() for _ in range(4)]
        assert [r.request_id for r in result] == ["A", "B", "C", "existing"]
