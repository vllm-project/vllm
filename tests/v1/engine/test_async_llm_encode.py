# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import AsyncMock

import pytest
import torch

from vllm.inputs import tokens_input
from vllm.outputs import PoolingOutput, PoolingRequestOutput
from vllm.pooling_params import PoolingParams
from vllm.v1.engine.async_llm import AsyncLLM


class _FinishedQueue:
    """Collector stub that hands back one finished pooling output."""

    def __init__(self, request_id: str):
        self.request_id = request_id
        self.output = PoolingRequestOutput(
            request_id, PoolingOutput(torch.zeros(2)), [1], 0, True
        )

    def get_nowait(self):
        return self.output

    async def get(self):
        return self.output

    def close(self):
        pass


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("data_parallel_rank", [None, 0, 3])
async def test_encode_forwards_data_parallel_rank(data_parallel_rank):
    engine = object.__new__(AsyncLLM)
    engine.log_requests = False
    engine.add_request = AsyncMock(return_value=_FinishedQueue("req"))

    kwargs = {}
    if data_parallel_rank is not None:
        kwargs["data_parallel_rank"] = data_parallel_rank
    outputs = [
        out
        async for out in engine.encode(
            tokens_input([1]), PoolingParams(task="embed"), "req", **kwargs
        )
    ]

    assert len(outputs) == 1
    engine.add_request.assert_awaited_once()
    assert (
        engine.add_request.call_args.kwargs["data_parallel_rank"] == data_parallel_rank
    )
