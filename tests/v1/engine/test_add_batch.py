# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The inputs of one pooling call reach the engine core as one message."""

import asyncio
import itertools
import time
from copy import copy
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest

from vllm.engine.protocol import EncodeInput, EngineClient
from vllm.exceptions import VLLMValidationError
from vllm.outputs import PoolingOutput, PoolingRequestOutput
from vllm.pooling_params import PoolingParams
from vllm.v1.engine import EngineCoreRequest, EngineCoreRequestType
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core_client import AsyncMPClient, EngineCoreClient
from vllm.v1.engine.exceptions import EngineGenerateError
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

ADD = EngineCoreRequestType.ADD
ADD_BATCH = EngineCoreRequestType.ADD_BATCH
ABORT = EngineCoreRequestType.ABORT


def make_request(index: int) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id=f"request-{index}",
        prompt_token_ids=[1, 2, 3, index],
        mm_features=None,
        sampling_params=None,
        pooling_params=PoolingParams(),
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


class RecordingSocket:
    def __init__(self, complete_sends: bool = True) -> None:
        self.messages: list[tuple[Any, ...]] = []
        self.complete_sends = complete_sends
        self.sends: list[asyncio.Future[None]] = []

    def send_multipart(self, message, copy: bool = True) -> asyncio.Future[None]:
        self.messages.append(tuple(message))
        future = asyncio.get_running_loop().create_future()
        if self.complete_sends:
            future.set_result(None)
        self.sends.append(future)
        return future

    def types(self) -> list[EngineCoreRequestType]:
        return [EngineCoreRequestType(bytes(m[1])) for m in self.messages]

    def decode(self, index: int, type_: Any = None) -> Any:
        return MsgpackDecoder(type_).decode(self.messages[index][2:])


@pytest.fixture
def socket() -> RecordingSocket:
    return RecordingSocket()


@pytest.fixture
def client(socket: RecordingSocket) -> AsyncMPClient:
    """An AsyncMPClient with just the state used to send requests."""
    client = object.__new__(AsyncMPClient)
    client.resources = SimpleNamespace(engine_dead=False)  # type: ignore[assignment]
    client.client_index = 0
    client.core_engine = b"\x00\x00"
    client.encoder = MsgpackEncoder()
    client.input_socket = socket  # type: ignore[assignment]
    client.ensure_alive = lambda: None  # type: ignore[method-assign]
    client._ensure_output_queue_task = lambda: None  # type: ignore[method-assign]
    return client


@pytest.fixture
def gate() -> list[asyncio.Event]:
    """Append an event to hold every registration until it is set."""
    return []


@pytest.fixture
def llm(client: AsyncMPClient, gate: list[asyncio.Event]) -> AsyncLLM:
    """An AsyncLLM that turns a prompt (an EngineCoreRequest) into a pooling
    request as add_request does: a random internal ID, registered, then sent
    or held. An input without a prompt fails before it is registered."""
    llm = object.__new__(AsyncLLM)
    llm.output_processor = OutputProcessor(None, collect_stats=False)
    client.shutdown = lambda timeout=None: None  # type: ignore[method-assign]
    llm.engine_core = client
    llm.log_requests = False
    llm.check_admission = lambda *args, **kwargs: None  # type: ignore[method-assign]

    async def add_new_request(request_id, prompt, params, hold=None, **kwargs):
        if prompt is None:
            raise VLLMValidationError(f"bad input {request_id}")
        request = copy(prompt)
        request.external_req_id = request_id
        request.request_id = f"{request_id}-{next(suffixes)}"
        queue = RequestOutputCollector(params.output_kind, request.request_id)
        if gate:
            await gate[0].wait()
        await llm._add_request(request, None, None, 0, queue, hold)
        return queue

    suffixes = itertools.count()
    llm._add_new_request = add_new_request  # type: ignore[method-assign]
    return llm


def inputs(count: int, fail_at: int | None = None) -> list[EncodeInput]:
    return [
        EncodeInput(
            None if i == fail_at else make_request(i),  # type: ignore[arg-type]
            PoolingParams(),
            f"request-{i}",
        )
        for i in range(count)
    ]


def unfinished(llm: AsyncLLM) -> list[str]:
    """External IDs of the requests the frontend still waits for."""
    states = llm.output_processor.request_states.values()
    return sorted(state.external_req_id for state in states)


def test_client_sends_one_message_per_call(client, socket):
    requests = [make_request(i) for i in range(3)]
    asyncio.run(client.add_requests_async(requests))
    asyncio.run(client.add_requests_async(requests[:1]))
    asyncio.run(client.add_requests_async([]))

    assert socket.types() == [ADD_BATCH, ADD]
    decoded = socket.decode(0, list[EngineCoreRequest])
    assert [(r.request_id, list(r.prompt_token_ids)) for r in decoded] == [
        (r.request_id, r.prompt_token_ids) for r in requests
    ]
    assert socket.decode(1, EngineCoreRequest).request_id == "request-0"


def external(ids: list[str]) -> list[str]:
    return [i.rsplit("-", 1)[0] for i in ids]


def finish(llm: AsyncLLM) -> None:
    """What the output handler does when every request is done."""
    for request_id, state in llm.output_processor.request_states.items():
        out = PoolingRequestOutput(
            request_id, PoolingOutput(data=None), [0], 0, finished=True
        )
        state.queue.put(out)


async def collect(generators) -> list[list[str]]:
    return [[out.request_id async for out in g] for g in generators]


def test_encode_batch_sends_one_message_and_streams_each_output(llm, socket):
    async def run() -> list[list[str]]:
        generators = await llm.encode_batch(inputs(3))
        assert socket.types() == [ADD_BATCH]
        assert unfinished(llm) == ["request-0", "request-1", "request-2"]
        finish(llm)
        return await collect(generators)

    outputs = asyncio.run(run())
    assert [external(ids) for ids in outputs] == [[f"request-{i}"] for i in range(3)]
    sent = socket.decode(0, list[EngineCoreRequest])
    assert [[r.request_id] for r in sent] == outputs


def test_overlapping_calls_with_the_same_ids_stay_apart(llm, socket, gate):
    """Request IDs come from the caller (X-Request-Id) and may repeat. Both
    calls are inside their first registration before either goes on."""
    gate.append(asyncio.Event())

    async def run() -> tuple[list[list[str]], list[list[str]]]:
        first = asyncio.create_task(llm.encode_batch(inputs(2)))
        second = asyncio.create_task(llm.encode_batch(inputs(2)))
        await asyncio.sleep(0)
        gate[0].set()
        first_generators, second_generators = await asyncio.gather(first, second)
        finish(llm)
        return await collect(first_generators), await collect(second_generators)

    first_outputs, second_outputs = asyncio.run(run())

    assert socket.types() == [ADD_BATCH, ADD_BATCH]
    sent = [socket.decode(i, list[EngineCoreRequest]) for i in range(2)]
    for requests in sent:
        assert external([r.request_id for r in requests]) == ["request-0", "request-1"]
    # Each call streams the outputs of the requests it sent itself.
    assert first_outputs == [[r.request_id] for r in sent[0]]
    assert second_outputs == [[r.request_id] for r in sent[1]]


def test_encode_batch_of_no_inputs_sends_nothing(llm, socket):
    assert asyncio.run(llm.encode_batch([])) == []
    assert socket.messages == []


def test_failing_input_fails_the_call_before_anything_is_sent(llm, socket):
    with pytest.raises(VLLMValidationError, match="bad input request-1"):
        asyncio.run(llm.encode_batch(inputs(3, fail_at=1)))

    # The request registered before the failure is removed; no ADD was sent.
    assert socket.types() == [ABORT]
    assert external(socket.decode(0)) == ["request-0"]
    assert unfinished(llm) == []


def test_partial_delivery_aborts_every_request(llm, client, socket):
    """One ADD per request (the default, and DP): the second send fails after
    the first reached the engine. The error type is the one encode raises."""
    client.add_requests_async = partial(EngineCoreClient.add_requests_async, client)
    add_one = client.add_request_async

    async def add_request_async(request: EngineCoreRequest) -> None:
        if request.external_req_id == "request-1":
            raise RuntimeError("send failed")
        await add_one(request)

    client.add_request_async = add_request_async

    with pytest.raises(EngineGenerateError) as error:
        asyncio.run(llm.encode_batch(inputs(3)))

    assert isinstance(error.value.__cause__, RuntimeError)
    assert socket.types() == [ADD, ABORT]
    assert external(socket.decode(1)) == ["request-0", "request-1", "request-2"]
    assert unfinished(llm) == []


def test_call_cancelled_during_the_send_aborts_every_request(llm, socket):
    socket.complete_sends = False

    async def run() -> None:
        task = asyncio.create_task(llm.encode_batch(inputs(3)))
        await asyncio.sleep(0)
        assert socket.types() == [ADD_BATCH]
        socket.complete_sends = True  # the abort
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert task.cancelled()

    asyncio.run(run())

    assert socket.types() == [ADD_BATCH, ABORT]
    assert external(socket.decode(1)) == ["request-0", "request-1", "request-2"]
    assert unfinished(llm) == []


def test_abort_of_one_output_stream_follows_the_batch(llm, socket):
    async def run() -> None:
        generators = await llm.encode_batch(inputs(3))
        task = asyncio.create_task(anext(generators[1]))
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())

    assert socket.types() == [ADD_BATCH, ABORT]
    assert external(socket.decode(1)) == ["request-1"]
    assert unfinished(llm) == ["request-0", "request-2"]


def test_engine_client_default_encodes_each_input():
    calls: list[tuple[Any, ...]] = []
    client = SimpleNamespace(
        encode=lambda *args, **kwargs: calls.append((args, kwargs))
    )
    x = EncodeInput("prompt", PoolingParams(), "request-0", None, 3)

    asyncio.run(EngineClient.encode_batch(client, [x, x], trace_headers={"t": "1"}))  # type: ignore[arg-type]

    assert calls == 2 * [
        (
            ("prompt", x.pooling_params, "request-0"),
            {"lora_request": None, "trace_headers": {"t": "1"}, "priority": 3},
        )
    ]
