# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from vllm import PoolingParams
from vllm.outputs import PoolingOutput, PoolingRequestOutput
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector


def _make_encode_harness(request_id: str):
    """Build a minimal AsyncLLM wired to a real OutputProcessor and collector."""
    output_processor = OutputProcessor(
        None,
        collect_stats=False,
        stream_interval=1,
        tracing_enabled=False,
    )
    collector = RequestOutputCollector(
        output_kind=RequestOutputKind.CUMULATIVE,
        request_id=request_id,
    )
    req = EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=None,
        pooling_params=PoolingParams(task="embed"),
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        external_req_id=request_id,
    )
    output_processor.add_request(req, prompt="hello", queue=collector)

    engine = AsyncLLM.__new__(AsyncLLM)
    engine.log_requests = False
    engine.output_processor = output_processor
    engine.engine_core = SimpleNamespace(
        abort_requests_async=AsyncMock(),
        shutdown=lambda timeout=None: None,
    )
    engine.add_request = AsyncMock(return_value=collector)  # type: ignore[method-assign]
    return engine, collector, output_processor


@pytest.mark.asyncio
async def test_encode_aborts_when_caller_closes_early():
    """Closing an AsyncLLM.encode() generator early (GeneratorExit) must abort
    the underlying EngineCore request, matching generate()."""
    request_id = "encode-early-close"
    engine, collector, output_processor = _make_encode_harness(request_id)

    collector.put(
        PoolingRequestOutput(
            request_id=request_id,
            outputs=PoolingOutput(data=torch.zeros(4)),
            prompt_token_ids=[1, 2, 3],
            num_cached_tokens=0,
            finished=False,
        )
    )

    seen = []
    async with aclosing(
        engine.encode("hello", PoolingParams(task="embed"), request_id)
    ) as stream:
        async for out in stream:
            seen.append(out)
            break

    assert len(seen) == 1
    assert not output_processor.has_unfinished_requests()
    engine.engine_core.abort_requests_async.assert_awaited_once_with([request_id])


@pytest.mark.asyncio
async def test_encode_aborts_when_task_cancelled():
    """Cancelling a task awaiting AsyncLLM.encode() aborts the EngineCore request."""
    request_id = "encode-cancelled"
    engine, _collector, output_processor = _make_encode_harness(request_id)
    started = asyncio.Event()

    async def run():
        stream = engine.encode("hello", PoolingParams(task="embed"), request_id)
        try:
            started.set()
            async for _ in stream:
                pass
        finally:
            await stream.aclose()

    task = asyncio.create_task(run())
    await started.wait()
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not output_processor.has_unfinished_requests()
    engine.engine_core.abort_requests_async.assert_awaited_once_with([request_id])
