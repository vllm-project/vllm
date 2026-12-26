# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.request import RequestStatus


def test_finish_requests_resolves_external_id():
    scheduler = create_scheduler()
    first, second, other = create_requests(num_requests=3)
    first.external_req_id = second.external_req_id = "user-request"
    other.external_req_id = "keep"
    for request in (first, second, other):
        scheduler.add_request(request)
    scheduler.schedule()

    aborted = scheduler.finish_requests(
        ["user-request", "user-request", first.request_id],
        RequestStatus.FINISHED_ABORTED,
    )

    assert len(aborted) == 2
    assert set(aborted) == {first, second}
    assert scheduler.requests == {other.request_id: other}
