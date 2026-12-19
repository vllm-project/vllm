# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import AsyncMock, Mock

import pytest
from starlette.requests import Request

from vllm.entrypoints.pooling.scoring.serving import ServingScores
from vllm.entrypoints.pooling.types import PoolingEngineInput, PoolingServeContext
from vllm.inputs import tokens_input
from vllm.pooling_params import PoolingParams


def _raw_request(headers: dict[str, str]) -> Request:
    return Request(
        {
            "type": "http",
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        }
    )


def _make_context(raw_request: Request | None) -> PoolingServeContext:
    return PoolingServeContext(
        request=Mock(),
        raw_request=raw_request,
        model_name="model",
        request_id="embd-test",
        pooling_params=PoolingParams(task="embed"),
        lora_request=None,
        priorities=None,
        prompt_extras=None,
        engine_inputs=[
            PoolingEngineInput(
                prompts=tokens_input(prompt_token_ids=[i]),
                params=PoolingParams(task="embed"),
                lora_requests=None,
                priorities=0,
            )
            for i in range(2)
        ],
    )


@pytest.mark.asyncio
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    "headers,expected_rank",
    [
        (None, None),
        ({}, None),
        ({"X-data-parallel-rank": "2"}, 2),
        ({"X-data-parallel-rank": "not-a-rank"}, None),
    ],
)
async def test_prepare_generators_forwards_data_parallel_rank(
    headers, expected_rank, monkeypatch: pytest.MonkeyPatch
):
    """Every prompt of a pooling request is sent to the rank in the header."""
    serving = object.__new__(ServingScores)
    serving.engine_client = Mock()
    serving.model_config = Mock()
    monkeypatch.setattr(serving, "_get_trace_headers", AsyncMock(return_value=None))
    monkeypatch.setattr(serving, "_log_inputs", Mock())
    monkeypatch.setattr(PoolingParams, "verify", Mock())

    raw_request = None if headers is None else _raw_request(headers)
    generators = await serving._prepare_generators(_make_context(raw_request))

    assert len(generators) == 2
    calls = serving.engine_client.encode.call_args_list
    assert [call.kwargs["data_parallel_rank"] for call in calls] == [expected_rank] * 2
