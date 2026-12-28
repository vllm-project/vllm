# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import random
from unittest.mock import patch

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.core.sched.request_queue import (
    RequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.metrics.iteration_workload import QueuedWorkloadTally
from vllm.v1.request import Request, RequestStatus

pytestmark = pytest.mark.cpu_test


def _reference_reorder(
    queue: RequestQueue,
    window: int,
    cached_by_id: dict[str, int],
) -> None:
    """Reference implementation using full-queue remove_requests + prepend_request."""
    head = list(itertools.islice(queue, window))
    slots = [
        i
        for i, req in enumerate(head)
        if req.status == RequestStatus.WAITING and not req.num_computed_tokens
    ]
    if len(slots) < 2:
        return
    order = sorted(slots, key=lambda i: (-cached_by_id.get(head[i].request_id, 0), i))
    if order == slots:
        return
    reordered = list(head)
    for slot, source in zip(slots, order):
        reordered[slot] = head[source]
    queue.remove_requests(head)
    for request in reversed(reordered):
        queue.prepend_request(request)


def _apply_pop_prepend(
    queue: RequestQueue,
    window: int,
    cached_by_id: dict[str, int],
) -> None:
    """Pop-front and prepend_requests reordering matching Scheduler."""
    head = list(itertools.islice(queue, window))
    slots = [
        i
        for i, req in enumerate(head)
        if req.status == RequestStatus.WAITING and not req.num_computed_tokens
    ]
    if len(slots) < 2:
        return
    order = sorted(slots, key=lambda i: (-cached_by_id.get(head[i].request_id, 0), i))
    if order == slots:
        return
    reordered = list(head)
    for slot, source in zip(slots, order):
        reordered[slot] = head[source]
    for _ in range(len(head)):
        queue.pop_request()
    queue.prepend_requests(reversed(reordered))


@pytest.mark.parametrize("enable_logging_iteration_details", [False, True])
def test_reorder_waiting_by_cached_prefix_large_queue_and_tally(
    enable_logging_iteration_details: bool,
):
    """Pop-and-prepend reordering matches full-queue remove+prepend across
    mixed waiting/blocked/partially-computed requests, cached-prefix ties, and
    a 10,000-request backlog while preserving the queued workload tally.
    """
    window = 16
    num_requests = 10_000
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        cache_aware_admission_window=window,
        cache_aware_admission_threshold=0.0,
        enable_logging_iteration_details=enable_logging_iteration_details,
    )
    requests = create_requests(
        num_requests=num_requests,
        num_tokens=16,
        same_prompt=True,
        req_ids=[f"r{i}" for i in range(num_requests)],
    )
    for request in requests:
        scheduler.add_request(request)

    # Pin blocked and partially-computed requests inside the window.
    requests[2].status = RequestStatus.WAITING_FOR_REMOTE_KVS
    requests[5].status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    requests[9].num_computed_tokens = 8
    for idx in (2, 5, 9):
        scheduler._refresh_queued_workload(requests[idx])

    # Include multiple ties (64, 48, 32, 16, 0) and deep hits near window end.
    cached_by_id = {
        "r0": 0,
        "r1": 16,
        "r3": 48,
        "r4": 32,
        "r6": 0,
        "r7": 48,
        "r8": 32,
        "r10": 16,
        "r11": 64,
        "r12": 0,
        "r13": 48,
        "r14": 32,
        "r15": 64,
    }

    ref_tally = QueuedWorkloadTally() if enable_logging_iteration_details else None
    ref_queue = create_request_queue(SchedulingPolicy.FCFS, ref_tally)
    for request in requests:
        ref_queue.add_request(request)
    _reference_reorder(ref_queue, window, cached_by_id)
    expected_ids = [r.request_id for r in ref_queue]

    tally_before = (
        scheduler.queued_workload_tally.summary()
        if scheduler.queued_workload_tally is not None
        else None
    )

    with patch.object(
        scheduler.kv_cache_manager,
        "get_num_cached_tokens",
        side_effect=lambda req: cached_by_id.get(req.request_id, 0),
    ):
        scheduler._reorder_waiting_by_cached_prefix()

    actual_ids = [r.request_id for r in scheduler.waiting]
    assert actual_ids == expected_ids
    # Pinned slots remain at their exact indices.
    assert actual_ids[2] == "r2"
    assert actual_ids[5] == "r5"
    assert actual_ids[9] == "r9"
    # Ties preserve arrival order (r11 before r15 for 64; r3, r7, r13 for 48).
    assert actual_ids.index("r11") < actual_ids.index("r15")
    assert actual_ids.index("r3") < actual_ids.index("r7") < actual_ids.index("r13")

    if scheduler.queued_workload_tally is not None:
        assert ref_tally is not None
        assert scheduler.queued_workload_tally.summary() == tally_before
        assert scheduler.queued_workload_tally.summary() == ref_tally.summary()


@pytest.mark.parametrize("policy", [SchedulingPolicy.FCFS, SchedulingPolicy.PRIORITY])
@pytest.mark.parametrize("with_tally", [False, True])
@pytest.mark.parametrize("window", [1, 4, 16, 32])
def test_pop_prepend_matches_remove_requests_across_queue_types(
    policy: SchedulingPolicy,
    with_tally: bool,
    window: int,
):
    """Pop-front + prepend_requests matches remove_requests + prepend_request
    across FCFS, Priority, and TalliedRequestQueue wrappers, including windows
    smaller than, equal to, and larger than the queue length.
    """
    rng = random.Random(42)
    for queue_len in (0, 1, 2, 16, 40):
        requests: list[Request] = create_requests(
            num_requests=queue_len,
            num_tokens=16,
            same_prompt=True,
            req_ids=[f"q{i}" for i in range(queue_len)],
        )
        cached_by_id: dict[str, int] = {}
        for i, req in enumerate(requests):
            req.priority = rng.randint(0, 3)
            req.arrival_time = float(i)
            roll = rng.random()
            if roll < 0.15:
                req.status = RequestStatus.WAITING_FOR_REMOTE_KVS
            elif roll < 0.30:
                req.num_computed_tokens = 8
            cached_by_id[req.request_id] = rng.choice([0, 0, 16, 32, 48])

        ref_tally = QueuedWorkloadTally() if with_tally else None
        opt_tally = QueuedWorkloadTally() if with_tally else None
        ref_q = create_request_queue(policy, ref_tally)
        opt_q = create_request_queue(policy, opt_tally)
        for req in requests:
            ref_q.add_request(req)
            opt_q.add_request(req)

        before_summary = opt_tally.summary() if opt_tally is not None else None
        _reference_reorder(ref_q, window, cached_by_id)
        _apply_pop_prepend(opt_q, window, cached_by_id)

        assert [r.request_id for r in opt_q] == [r.request_id for r in ref_q]
        if opt_tally is not None:
            assert ref_tally is not None
            assert opt_tally.summary() == before_summary
            assert opt_tally.summary() == ref_tally.summary()
