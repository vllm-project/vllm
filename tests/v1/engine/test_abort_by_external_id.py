# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio

from tests.v1.core.utils import create_requests, create_scheduler

from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.request import RequestStatus


def test_finish_requests_resolves_external_id():
    scheduler = create_scheduler()
    [request] = create_requests(num_requests=1)
    request.external_req_id = "user-request"
    scheduler.add_request(request)
    scheduler.schedule()

    aborted = scheduler.finish_requests(
        "user-request", RequestStatus.FINISHED_ABORTED
    )

    assert aborted == [request]
    assert request.request_id not in scheduler.requests


class _OutputProcessor:
    external_req_ids: dict[str, list[str]] = {}

    def abort_requests(self, request_ids, internal):
        return []


class _EngineCore:
    def __init__(self):
        self.aborted = []

    async def abort_requests_async(self, request_ids):
        self.aborted.extend(request_ids)


def test_abort_forwards_unknown_external_id():
    llm = object.__new__(AsyncLLM)
    llm.output_processor = _OutputProcessor()
    llm.engine_core = _EngineCore()
    llm.log_requests = False

    asyncio.run(llm.abort("user-request"))

    assert llm.engine_core.aborted == ["user-request"]
