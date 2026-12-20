# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from types import SimpleNamespace

import pytest

from vllm.entrypoints.pooling.base.serving import (
    _MAX_CONCURRENT_BATCHED_RENDERS,
    PoolingBaseServing,
)
from vllm.exceptions import VLLMValidationError


class _TestPoolingServing(PoolingBaseServing):
    def get_io_processor(self, request):
        raise NotImplementedError

    def _build_response(self, ctx):
        raise NotImplementedError


@pytest.mark.asyncio
async def test_batched_render_stops_submitting_after_budget_rejection():
    serving = object.__new__(_TestPoolingServing)
    requests = list(range(_MAX_CONCURRENT_BATCHED_RENDERS * 3))
    started = []
    initial_batch_started = asyncio.Event()
    rejected = asyncio.Event()
    completed = []

    class IOProcessor:
        def get_request_factory_online(self, ctx):
            return requests

        async def render_async(self, request, budgets):
            started.append(request)
            if request == 0:
                await initial_batch_started.wait()
                rejected.set()
                raise VLLMValidationError("request budget exceeded")
            if len(started) == _MAX_CONCURRENT_BATCHED_RENDERS:
                initial_batch_started.set()
            await rejected.wait()
            await asyncio.sleep(0.01)
            completed.append(request)

    with pytest.raises(VLLMValidationError, match="budget exceeded"):
        await serving._preprocessing(IOProcessor(), SimpleNamespace())

    assert len(completed) == _MAX_CONCURRENT_BATCHED_RENDERS - 1
    assert len(started) == _MAX_CONCURRENT_BATCHED_RENDERS
