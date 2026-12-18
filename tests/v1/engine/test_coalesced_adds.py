# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Requests added in one event loop iteration reach the engine as one message."""

import asyncio
import gc
import queue
import threading
import time
from collections import deque
from types import SimpleNamespace
from typing import Any

import pytest
import zmq

from vllm.pooling_params import PoolingParams
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine import EngineCoreRequest, EngineCoreRequestType
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState
from vllm.v1.engine.core_client import (
    AsyncMPClient,
    _with_packed_prompt,
    coalesce_add_requests,
)
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

ADD = EngineCoreRequestType.ADD
ADD_BATCH = EngineCoreRequestType.ADD_BATCH
ABORT = EngineCoreRequestType.ABORT
ENGINE = b"\x00\x00"


def make_request(index: int) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id=f"request-{index}",
        external_req_id=f"external-{index}",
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


def make_client(complete_sends: bool = True) -> tuple[AsyncMPClient, RecordingSocket]:
    """An AsyncMPClient with just the state used to send requests."""
    client = object.__new__(AsyncMPClient)
    socket = RecordingSocket(complete_sends)
    client.resources = SimpleNamespace(engine_dead=False)  # type: ignore[assignment]
    client.client_index = 0
    client.core_engine = ENGINE
    client.encoder = MsgpackEncoder()
    client.input_socket = socket  # type: ignore[assignment]
    client._pending_adds = None
    client.ensure_alive = lambda: None  # type: ignore[method-assign]
    client._ensure_output_queue_task = lambda: None  # type: ignore[method-assign]
    return client, socket


def message_types(socket: RecordingSocket) -> list[EngineCoreRequestType]:
    return [EngineCoreRequestType(bytes(message[1])) for message in socket.messages]


def decode_message(socket: RecordingSocket, index: int, type_: Any = None) -> Any:
    return MsgpackDecoder(type_).decode(socket.messages[index][2:])


async def start_adds(client: AsyncMPClient, count: int) -> list[asyncio.Task[None]]:
    """Tasks that have each added one request, before the flush has run."""
    with coalesce_add_requests():
        tasks = [
            asyncio.create_task(client.add_request_async(make_request(i)))
            for i in range(count)
        ]
        await asyncio.sleep(0)
    assert client._pending_adds is not None
    return tasks


def test_adds_of_one_loop_iteration_are_sent_as_one_message():
    client, socket = make_client()
    requests = [make_request(i) for i in range(4)]

    async def add_all() -> None:
        with coalesce_add_requests():
            await asyncio.gather(
                *(client.add_request_async(request) for request in requests)
            )

    asyncio.run(add_all())

    assert message_types(socket) == [ADD_BATCH]
    engine, _, *frames = socket.messages[0]
    assert engine == ENGINE
    decoded = MsgpackDecoder(list[EngineCoreRequest]).decode(frames)
    assert [request.request_id for request in decoded] == [
        request.request_id for request in requests
    ]
    assert [list(request.prompt_token_ids) for request in decoded] == [
        request.prompt_token_ids for request in requests
    ]


def test_one_add_and_adds_outside_the_scope_are_sent_one_by_one():
    client, socket = make_client()

    async def add() -> None:
        with coalesce_add_requests():
            await client.add_request_async(make_request(0))
        await asyncio.gather(
            client.add_request_async(make_request(1)),
            client.add_request_async(make_request(2)),
        )

    asyncio.run(add())

    assert message_types(socket) == [ADD, ADD, ADD]


def test_send_failure_reaches_every_caller():
    client, _ = make_client()

    def fail() -> None:
        raise RuntimeError("engine is dead")

    client.ensure_alive = fail  # type: ignore[method-assign]

    async def add_all() -> list[Any]:
        with coalesce_add_requests():
            return await asyncio.gather(
                *(client.add_request_async(make_request(i)) for i in range(3)),
                return_exceptions=True,
            )

    results = asyncio.run(add_all())

    assert [str(result) for result in results] == ["engine is dead"] * 3
    assert client._pending_adds is None


def test_request_of_a_caller_cancelled_before_the_send_is_not_sent():
    client, socket = make_client()

    async def run() -> list[Any]:
        tasks = await start_adds(client, 3)
        tasks[1].cancel()
        return await asyncio.gather(*tasks, return_exceptions=True)

    results = asyncio.run(run())

    assert isinstance(results[1], asyncio.CancelledError)
    assert results[0] is None and results[2] is None
    assert message_types(socket) == [ADD_BATCH]
    decoded = decode_message(socket, 0, list[EngineCoreRequest])
    assert [request.request_id for request in decoded] == ["request-0", "request-2"]


def test_no_message_when_every_caller_is_cancelled_before_the_send():
    client, socket = make_client()

    async def run() -> None:
        tasks = await start_adds(client, 2)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.sleep(0)

    asyncio.run(run())

    assert socket.messages == []
    assert client._pending_adds is None


def test_request_of_a_caller_cancelled_during_the_send_is_aborted():
    client, socket = make_client(complete_sends=False)

    async def run() -> list[Any]:
        tasks = await start_adds(client, 3)
        await asyncio.sleep(0)
        assert message_types(socket) == [ADD_BATCH]
        tasks[1].cancel()
        await asyncio.sleep(0)
        # Not before the requests have been sent.
        assert message_types(socket) == [ADD_BATCH]
        socket.sends[0].set_result(None)
        return await asyncio.gather(*tasks, return_exceptions=True)

    results = asyncio.run(run())

    assert isinstance(results[1], asyncio.CancelledError)
    assert results[0] is None and results[2] is None
    assert message_types(socket) == [ADD_BATCH, ABORT]
    assert len(decode_message(socket, 0, list[EngineCoreRequest])) == 3
    assert decode_message(socket, 1) == ["request-1"]


def test_request_of_a_caller_cancelled_right_after_the_send_is_aborted():
    client, socket = make_client(complete_sends=False)

    async def run() -> list[Any]:
        tasks = await start_adds(client, 2)
        await asyncio.sleep(0)
        socket.sends[0].set_result(None)
        await asyncio.sleep(0)
        # The send is complete, the caller has not resumed yet.
        tasks[0].cancel()
        return await asyncio.gather(*tasks, return_exceptions=True)

    results = asyncio.run(run())

    assert isinstance(results[0], asyncio.CancelledError)
    assert results[1] is None
    assert message_types(socket) == [ADD_BATCH, ABORT]
    assert decode_message(socket, 1) == ["request-0"]


def test_abort_is_sent_after_the_adds_of_the_same_loop_iteration():
    client, socket = make_client()

    async def run() -> None:
        with coalesce_add_requests():
            await asyncio.gather(
                client.add_request_async(make_request(0)),
                client.add_request_async(make_request(1)),
                client.abort_requests_async(["request-0"]),
            )
        await asyncio.sleep(0)

    asyncio.run(run())

    assert message_types(socket) == [ADD_BATCH, ABORT]
    assert decode_message(socket, 1) == ["request-0"]
    assert client._pending_adds is None


def test_task_created_in_the_scope_adds_one_by_one_after_the_scope():
    client, socket = make_client()

    async def run() -> None:
        scope_ended = asyncio.Event()

        async def add_late() -> None:
            await scope_ended.wait()
            await asyncio.gather(
                client.add_request_async(make_request(0)),
                client.add_request_async(make_request(1)),
            )

        with coalesce_add_requests():
            late = asyncio.create_task(add_late())
            await asyncio.sleep(0)
        scope_ended.set()
        await late

    asyncio.run(run())

    assert message_types(socket) == [ADD, ADD]


def test_send_failure_after_every_caller_was_cancelled_is_retrieved():
    client, socket = make_client(complete_sends=False)
    unhandled: list[dict[str, Any]] = []

    async def run() -> None:
        asyncio.get_running_loop().set_exception_handler(
            lambda loop, context: unhandled.append(context)
        )
        tasks = await start_adds(client, 2)
        await asyncio.sleep(0)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        socket.sends[0].set_exception(RuntimeError("engine is dead"))
        await asyncio.sleep(0)
        del tasks
        gc.collect()
        await asyncio.sleep(0)

    asyncio.run(run())
    gc.collect()

    assert unhandled == []
    # The requests never reached the engine, so there is nothing to abort.
    assert message_types(socket) == [ADD_BATCH]


def test_request_that_cannot_be_encoded_fails_alone():
    client, socket = make_client()
    encoder = client.encoder

    def encode(obj: Any) -> Any:
        requests = obj if isinstance(obj, list) else [obj]
        if any(request.request_id == "request-1" for request in requests):
            raise TypeError("cannot encode request-1")
        return encoder.encode(obj)

    client.encoder = SimpleNamespace(encode=encode)  # type: ignore[assignment]

    async def add_all() -> list[Any]:
        with coalesce_add_requests():
            return await asyncio.gather(
                *(client.add_request_async(make_request(i)) for i in range(3)),
                return_exceptions=True,
            )

    results = asyncio.run(add_all())

    assert results[0] is None and results[2] is None
    assert isinstance(results[1], TypeError)
    assert message_types(socket) == [ADD, ADD]
    assert [
        decode_message(socket, i, EngineCoreRequest).request_id for i in range(2)
    ] == ["request-0", "request-2"]


def make_async_llm(client: AsyncMPClient) -> AsyncLLM:
    """An AsyncLLM with just the state used to register and add a request."""
    llm = object.__new__(AsyncLLM)
    llm.output_processor = OutputProcessor(None, collect_stats=False)
    client.shutdown = lambda timeout=None: None  # type: ignore[method-assign]
    llm.engine_core = client
    llm.log_requests = False
    llm.check_admission = lambda *args, **kwargs: None  # type: ignore[method-assign]
    return llm


async def start_llm_adds(llm: AsyncLLM, count: int) -> list[asyncio.Task[None]]:
    def add(index: int) -> Any:
        request = make_request(index)
        queue = RequestOutputCollector(RequestOutputKind.FINAL_ONLY, request.request_id)
        return llm._add_request(request, None, None, 0, queue)

    with coalesce_add_requests():
        tasks = [asyncio.create_task(add(i)) for i in range(count)]
        await asyncio.sleep(0)
    assert llm.output_processor.get_num_unfinished_requests() == count
    return tasks


def test_frontend_forgets_requests_of_a_call_cancelled_before_the_send():
    client, socket = make_client()
    llm = make_async_llm(client)

    async def run() -> None:
        tasks = await start_llm_adds(llm, 4)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(run())

    assert socket.messages == []
    assert llm.output_processor.get_num_unfinished_requests() == 0


def test_frontend_forgets_a_request_cancelled_during_the_send():
    client, socket = make_client(complete_sends=False)
    llm = make_async_llm(client)

    async def run() -> None:
        tasks = await start_llm_adds(llm, 3)
        await asyncio.sleep(0)
        tasks[1].cancel()
        await asyncio.sleep(0)
        socket.sends[0].set_result(None)
        await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(run())

    assert message_types(socket) == [ADD_BATCH, ABORT]
    assert decode_message(socket, 1) == ["request-1"]
    # The two other requests wait for their outputs.
    assert sorted(llm.output_processor.request_states) == ["request-0", "request-2"]


def test_frontend_forgets_a_request_whose_send_failed():
    client, _ = make_client()
    llm = make_async_llm(client)

    def fail() -> None:
        raise RuntimeError("engine is dead")

    client.ensure_alive = fail  # type: ignore[method-assign]

    async def run() -> None:
        request = make_request(0)
        queue = RequestOutputCollector(RequestOutputKind.FINAL_ONLY, request.request_id)
        await llm._add_request(request, None, None, 0, queue)

    with pytest.raises(RuntimeError, match="engine is dead"):
        asyncio.run(run())

    assert llm.output_processor.get_num_unfinished_requests() == 0


def make_engine() -> tuple[EngineCoreProc, list[Any]]:
    """An EngineCoreProc with just the state used by input handling."""
    engine = object.__new__(EngineCoreProc)
    engine.input_queue = queue.Queue()
    engine._deferred_inputs = deque()
    engine._reject_add = lambda request: request == "paused"  # type: ignore[method-assign]
    added: list[Any] = []

    def add_request(request: Any, request_wave: int = 0) -> None:
        added.append((request, request_wave))

    engine.add_request = add_request  # type: ignore[method-assign]
    return engine, added


def test_engine_admits_every_request_of_a_batch():
    engine, added = make_engine()

    engine._handle_client_request(ADD_BATCH, [("a", 0), ("paused", 0), ("b", 1)])

    assert added == [("a", 0), ("b", 1)]


def test_engine_batch_uses_the_add_rejection_check():
    """ADD_BATCH members go through the same rejection check as ADD."""
    engine, added = make_engine()
    del engine._reject_add  # the real EngineCoreProc._reject_add
    engine.shutdown_state = EngineShutdownState.RUNNING
    engine.reject_new_requests = False

    engine._handle_client_request(ADD_BATCH, [("a", 0), ("b", 1)])

    assert added == [("a", 0), ("b", 1)]


def test_input_thread_reports_a_rejected_request_and_keeps_the_others():
    """A request of a batch that fails preprocessing gets its own error; the
    others are queued for the engine."""
    identity = (0).to_bytes(2, "little")
    engine = object.__new__(EngineCoreProc)
    engine.vllm_config = SimpleNamespace(  # type: ignore[assignment]
        model_config=SimpleNamespace(enable_prompt_embeds=False)
    )
    engine.tensor_ipc_receiver = None
    engine.input_queue = queue.Queue()
    engine._make_ready_response = lambda: None  # type: ignore[method-assign,assignment,return-value]
    rejected: list[str] = []

    def preprocess_add_request(request: EngineCoreRequest) -> Any:
        if request.request_id == "request-1":
            raise RuntimeError("bad request")
        return (request.request_id, 0)

    engine.preprocess_add_request = preprocess_add_request  # type: ignore[method-assign,assignment]
    engine._handle_request_preproc_error = (  # type: ignore[method-assign]
        lambda request: rejected.append(request.request_id)
    )

    ctx = zmq.Context()
    router = ctx.socket(zmq.ROUTER)
    try:
        router.bind("tcp://127.0.0.1:0")
        address = router.getsockopt_string(zmq.LAST_ENDPOINT)
        ready_event = threading.Event()
        threading.Thread(
            target=engine.process_input_sockets,
            args=([address], None, identity, ready_event),
            daemon=True,
        ).start()
        assert router.poll(timeout=5000) == zmq.POLLIN
        assert router.recv_multipart()[0] == identity

        requests = [_with_packed_prompt(make_request(i)) for i in range(3)]
        router.send_multipart(
            (identity, ADD_BATCH.value, *MsgpackEncoder().encode(requests))
        )
        request_type, admitted = engine.input_queue.get(timeout=5)
    finally:
        router.close(linger=0)
        ctx.term()

    assert request_type == ADD_BATCH
    assert admitted == [("request-0", 0), ("request-2", 0)]
    assert rejected == ["request-1"]
