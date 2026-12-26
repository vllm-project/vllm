# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A request whose send to the engine fails leaves no state in the frontend."""

import asyncio
import time

import pytest

from vllm.pooling_params import PoolingParams
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector


class FailingClient:
    def __init__(self, error: BaseException) -> None:
        self.error = error

    async def add_request_async(self, request: EngineCoreRequest) -> None:
        raise self.error


def make_llm(error: BaseException) -> AsyncLLM:
    """An AsyncLLM with just the state used to register and add a request."""
    llm = object.__new__(AsyncLLM)
    llm.output_processor = OutputProcessor(None, collect_stats=False)
    llm.engine_core = FailingClient(error)  # type: ignore[assignment]
    llm.log_requests = False
    llm.check_admission = lambda *args, **kwargs: None  # type: ignore[method-assign]
    return llm


def add(llm: AsyncLLM, resumable: bool = False) -> None:
    request = EngineCoreRequest(
        request_id="request-0",
        external_req_id="external-0",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=None,
        pooling_params=PoolingParams(),
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=resumable,
    )
    queue = RequestOutputCollector(RequestOutputKind.FINAL_ONLY, request.request_id)
    asyncio.run(llm._add_request(request, None, None, 0, queue))


@pytest.mark.parametrize(
    "error", [RuntimeError("engine is dead"), asyncio.CancelledError()]
)
def test_failed_send_removes_the_request(error: BaseException):
    llm = make_llm(error)

    with pytest.raises(type(error)):
        add(llm)

    assert llm.output_processor.get_num_unfinished_requests() == 0


def test_failed_send_keeps_a_streaming_input_session():
    """Its own handler cleans up a resumable request."""
    llm = make_llm(RuntimeError("engine is dead"))

    with pytest.raises(RuntimeError):
        add(llm, resumable=True)

    assert llm.output_processor.get_num_unfinished_requests() == 1
