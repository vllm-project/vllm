# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Roll back local request registration when the engine send fails."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from vllm.config import ModelConfig, VllmConfig
from vllm.inputs import tokens_input
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core_client import EngineCoreClient
from vllm.v1.engine.llm_engine import LLMEngine
from vllm.v1.executor import Executor
from vllm.v1.serial_utils import MsgpackEncoder

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def config():
    return VllmConfig(
        model_config=ModelConfig(model="facebook/opt-125m", skip_tokenizer_init=True)
    )


@pytest.fixture
def core(monkeypatch):
    """Only the separate engine process is simulated."""
    client = Mock()
    client.resources.engine_dead = False
    client.get_supported_tasks.return_value = ("generate",)
    client.get_supported_tasks_async = AsyncMock(return_value=("generate",))
    client.get_output_async = asyncio.Queue().get
    client.add_request_async = AsyncMock()
    client.abort_requests_async = AsyncMock()
    for factory in ("make_client", "make_async_mp_client"):
        monkeypatch.setattr(EngineCoreClient, factory, lambda **kwargs: client)
    return client


def _fail_send(n):
    if n == 1:
        return MsgpackEncoder().encode
    return [None, OverflowError("second send failed")]


def _assert_rolled_back(engine, send, abort, n):
    assert send.call_count == n
    sent = {call.args[0].request_id for call in send.call_args_list}
    assert len(sent) == n
    abort.assert_called_once()
    assert set(abort.call_args.args[0]) == sent
    assert engine.get_num_unfinished_requests() == 0
    assert not engine.output_processor.parent_requests
    assert not engine.output_processor.external_req_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [1, 2])
async def test_async_send_failure_rolls_back_all_requests(config, core, n):
    core.add_request_async.side_effect = _fail_send(n)
    engine = AsyncLLM(config, Executor, log_stats=False)
    params = SamplingParams(n=n, detokenize=False, max_tokens=1)
    try:
        with pytest.raises(OverflowError):
            await engine.add_request(
                "req", tokens_input([1]), params, priority=2**64 if n == 1 else 0
            )
        _assert_rolled_back(
            engine, core.add_request_async, core.abort_requests_async, n
        )
    finally:
        engine.shutdown()


@pytest.mark.parametrize("n", [1, 2])
def test_sync_send_failure_rolls_back_all_requests(config, core, n):
    core.add_request.side_effect = _fail_send(n)
    engine = LLMEngine(config, Executor, log_stats=False, multiprocess_mode=True)
    params = SamplingParams(n=n, detokenize=False, max_tokens=1)
    with pytest.raises(OverflowError):
        engine.add_request(
            "req", tokens_input([1]), params, priority=2**64 if n == 1 else 0
        )
    _assert_rolled_back(engine, core.add_request, core.abort_requests, n)


@pytest.mark.asyncio
async def test_async_add_request_keeps_state_when_engine_accepts(config, core):
    engine = AsyncLLM(config, Executor, log_stats=False)
    try:
        params = SamplingParams(detokenize=False, max_tokens=1)
        await engine.add_request("req", tokens_input([1]), params)
        assert engine.get_num_unfinished_requests() == 1
        core.abort_requests_async.assert_not_awaited()
        await engine.abort("req")
    finally:
        engine.shutdown()


def test_sync_add_request_keeps_state_when_engine_accepts(config, core):
    engine = LLMEngine(config, Executor, log_stats=False, multiprocess_mode=True)
    params = SamplingParams(detokenize=False, max_tokens=1)
    engine.add_request("req", tokens_input([1]), params)
    assert engine.get_num_unfinished_requests() == 1
    core.abort_requests.assert_not_called()
    engine.abort_request(["req"])
