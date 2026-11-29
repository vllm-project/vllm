# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Regression tests for MPClient utility future cleanup on output-loop exit."""

import asyncio
import contextlib
import threading
import time
from collections.abc import Callable, Generator
from typing import Any

import msgspec
import pytest
import zmq
import zmq.asyncio

from vllm.config import CacheConfig, ParallelConfig
from vllm.v1.engine import EngineCoreOutputs, UtilityOutput, UtilityResult
from vllm.v1.engine import core_client as core_client_module
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.engine.core_client import (
    AsyncMPClient,
    DPLBAsyncMPClient,
    SyncMPClient,
)
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.engine.utils import CoreEngineLaunch, EngineZmqAddresses
from vllm.v1.serial_utils import MsgpackEncoder

pytestmark = pytest.mark.cpu_test

ENGINE_ID = (0).to_bytes(2, "little")


class _StubVllmConfig:
    """Minimal VllmConfig stand-in for CPU-only tests without a device platform."""

    def __init__(self) -> None:
        self.parallel_config = ParallelConfig()
        self.cache_config = CacheConfig()
        self.model_config = None


async def _wait_until_async(
    predicate: Callable[[], bool], timeout: float = 2.0
) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for condition")
        await asyncio.sleep(0)


async def _wait_for_async_utility_in_flight(
    client: AsyncMPClient, engine_in: zmq.asyncio.Socket
) -> None:
    # Receiving on engine_in proves the utility request crossed the ZMQ socket.
    await asyncio.wait_for(engine_in.recv_multipart(), timeout=2.0)
    await _wait_until_async(
        lambda: (
            len(client.utility_results) == 1
            and client.resources.output_queue_task is not None
        )
    )


def _wait_for_sync_utility_in_flight(
    client: SyncMPClient, engine_in: zmq.Socket
) -> None:
    assert engine_in.poll(timeout=2000), "Timed out waiting for utility request"
    engine_in.recv_multipart()
    assert len(client.utility_results) == 1


def _install_fake_engine_launcher(
    monkeypatch: pytest.MonkeyPatch,
    ctx: zmq.Context[Any],
) -> dict[str, Any]:
    """Replace EngineCore subprocess launch with local ZMQ peer sockets."""
    peers: dict[str, Any] = {}

    @contextlib.contextmanager
    def _fake_launch_core_engines(
        vllm_config: Any,
        executor_class: Any,
        collect_stats: bool,
        addresses: EngineZmqAddresses,
    ) -> Generator[CoreEngineLaunch]:
        engine_in = ctx.socket(zmq.DEALER)
        engine_in.setsockopt(zmq.IDENTITY, ENGINE_ID)
        engine_in.connect(addresses.inputs[0])

        engine_out = ctx.socket(zmq.PUSH)
        engine_out.connect(addresses.outputs[0])

        # Complete MPClient's real ready handshake with an empty payload.
        zmq.Socket.shadow(engine_in).send(b"")
        peers["engine_in"] = engine_in
        peers["engine_out"] = engine_out
        yield CoreEngineLaunch(
            engine_manager=None,
            coordinator=None,
            addresses=addresses,
            tensor_queue=None,
        )

    monkeypatch.setattr(
        core_client_module, "launch_core_engines", _fake_launch_core_engines
    )
    return peers


def _make_async_mp_client(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[AsyncMPClient, zmq.asyncio.Socket, zmq.asyncio.Socket, zmq.asyncio.Context]:
    ctx = zmq.asyncio.Context()
    peers = _install_fake_engine_launcher(monkeypatch, ctx)
    client = AsyncMPClient(
        vllm_config=_StubVllmConfig(),  # type: ignore[arg-type]
        executor_class=object,  # type: ignore[arg-type]
        collect_stats=False,
    )
    return client, peers["engine_in"], peers["engine_out"], ctx


def _make_sync_mp_client(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[SyncMPClient, zmq.Socket, zmq.Socket, zmq.Context]:
    ctx = zmq.Context()
    peers = _install_fake_engine_launcher(monkeypatch, ctx)
    client = SyncMPClient(
        vllm_config=_StubVllmConfig(),  # type: ignore[arg-type]
        executor_class=object,  # type: ignore[arg-type]
        collect_stats=False,
    )
    return client, peers["engine_in"], peers["engine_out"], ctx


def _cleanup_sync(
    client: SyncMPClient,
    engine_in: zmq.Socket,
    engine_out: zmq.Socket,
    ctx: zmq.Context,
) -> None:
    client.shutdown()
    client.output_queue_thread.join(timeout=2.0)
    engine_in.close(linger=0)
    engine_out.close(linger=0)
    ctx.term()


async def _cleanup_async(
    client: AsyncMPClient,
    engine_in: zmq.asyncio.Socket,
    engine_out: zmq.asyncio.Socket,
    ctx: zmq.asyncio.Context,
) -> None:
    client.shutdown()
    task = getattr(client.resources, "output_queue_task", None)
    if task is not None and not task.done():
        await asyncio.gather(task, return_exceptions=True)
    engine_in.close(linger=0)
    engine_out.close(linger=0)
    ctx.term()


@pytest.mark.asyncio
async def test_async_utility_fails_on_engine_core_dead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, engine_in, engine_out, ctx = _make_async_mp_client(monkeypatch)
    try:
        util_task = asyncio.create_task(client.call_utility_async("sleep", 1))
        await _wait_for_async_utility_in_flight(client, engine_in)

        await engine_out.send_multipart([EngineCoreProc.ENGINE_CORE_DEAD])

        with pytest.raises(EngineDeadError):
            await asyncio.wait_for(util_task, timeout=2.0)
        assert not client.utility_results

        # Subsequent utility calls fail immediately instead of hanging.
        with pytest.raises(EngineDeadError):
            await asyncio.wait_for(client.call_utility_async("sleep", 1), timeout=2.0)
        assert not client.utility_results
    finally:
        await _cleanup_async(client, engine_in, engine_out, ctx)


@pytest.mark.asyncio
async def test_async_utility_fails_on_decode_error_without_hanging_later_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, engine_in, engine_out, ctx = _make_async_mp_client(monkeypatch)
    try:
        util_task = asyncio.create_task(client.call_utility_async("sleep", 1))
        await _wait_for_async_utility_in_flight(client, engine_in)

        # Send invalid msgpack frame so decoder.decode raises DecodeError.
        await engine_out.send_multipart([b"\xc1"])

        with pytest.raises(msgspec.DecodeError):
            await asyncio.wait_for(util_task, timeout=2.0)
        assert not client.utility_results
        assert not client.resources.engine_dead

        # Output loop is dead; subsequent utility calls must not hang forever.
        with pytest.raises(msgspec.DecodeError):
            await asyncio.wait_for(client.call_utility_async("sleep", 1), timeout=2.0)
        assert not client.utility_results
    finally:
        await _cleanup_async(client, engine_in, engine_out, ctx)


@pytest.mark.asyncio
async def test_async_utility_fails_on_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, engine_in, engine_out, ctx = _make_async_mp_client(monkeypatch)
    try:
        util_task = asyncio.create_task(client.call_utility_async("sleep", 1))
        await _wait_for_async_utility_in_flight(client, engine_in)

        client.shutdown()

        with pytest.raises(EngineDeadError):
            await asyncio.wait_for(util_task, timeout=2.0)
        assert not client.utility_results
        assert client.resources.stop_requested is True
    finally:
        await _cleanup_async(client, engine_in, engine_out, ctx)


@pytest.mark.asyncio
async def test_async_utility_send_error_does_not_leak_call_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, engine_in, engine_out, ctx = _make_async_mp_client(monkeypatch)
    try:
        # Closing the client before starting the output loop causes the send
        # itself to fail with a ZMQ error instead of failing in the loop.
        client.shutdown()
        with pytest.raises((EngineDeadError, zmq.ZMQError)):
            await client.call_utility_async("sleep", 1)
        assert not client.utility_results
    finally:
        await _cleanup_async(client, engine_in, engine_out, ctx)


@pytest.mark.asyncio
async def test_async_cancelled_utility_call_keeps_output_loop_healthy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, engine_in, engine_out, ctx = _make_async_mp_client(monkeypatch)
    encoder = MsgpackEncoder()
    try:
        util_task = asyncio.create_task(client.call_utility_async("slow_op"))
        await _wait_for_async_utility_in_flight(client, engine_in)
        cancelled_call_id = next(iter(client.utility_results))

        util_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await util_task

        # Late reply for the cancelled call must not break the output loop.
        late_reply = EngineCoreOutputs(
            utility_output=UtilityOutput(
                call_id=cancelled_call_id, result=UtilityResult("late")
            )
        )
        await engine_out.send_multipart(encoder.encode(late_reply))

        next_task = asyncio.create_task(client.call_utility_async("fast_op"))
        await asyncio.wait_for(engine_in.recv_multipart(), timeout=2.0)
        await _wait_until_async(
            lambda: any(cid != cancelled_call_id for cid in client.utility_results)
        )
        next_call_id = next(
            cid for cid in client.utility_results if cid != cancelled_call_id
        )
        ok_reply = EngineCoreOutputs(
            utility_output=UtilityOutput(
                call_id=next_call_id, result=UtilityResult("ok")
            )
        )
        await engine_out.send_multipart(encoder.encode(ok_reply))

        assert await asyncio.wait_for(next_task, timeout=2.0) == "ok"
        assert not client.utility_results
    finally:
        await _cleanup_async(client, engine_in, engine_out, ctx)


@pytest.mark.asyncio
async def test_async_eep_wait_future_fails_on_engine_core_dead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, engine_in, engine_out, ctx = _make_async_mp_client(monkeypatch)
    try:
        fut = DPLBAsyncMPClient._eep_wait_for_setup_switch_complete(client)  # type: ignore[arg-type]
        await _wait_until_async(
            lambda: (
                len(client.utility_results) == 1
                and client.resources.output_queue_task is not None
            )
        )
        await engine_out.send_multipart([EngineCoreProc.ENGINE_CORE_DEAD])

        with pytest.raises(EngineDeadError):
            await asyncio.wait_for(fut, timeout=2.0)
        assert not client.utility_results

        with pytest.raises(EngineDeadError):
            DPLBAsyncMPClient._eep_wait_for_setup_switch_complete(client)  # type: ignore[arg-type]
        assert not client.utility_results
    finally:
        await _cleanup_async(client, engine_in, engine_out, ctx)


def test_sync_utility_fails_on_engine_core_dead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, engine_in, engine_out, ctx = _make_sync_mp_client(monkeypatch)
    try:
        result_box: dict[str, BaseException] = {}

        def worker() -> None:
            try:
                client.call_utility("sleep", 1)
            except BaseException as exc:
                result_box["exc"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        _wait_for_sync_utility_in_flight(client, engine_in)

        engine_out.send_multipart([EngineCoreProc.ENGINE_CORE_DEAD])
        thread.join(timeout=2.0)
        assert not thread.is_alive(), (
            "SyncMPClient.call_utility hung on ENGINE_CORE_DEAD"
        )
        assert isinstance(result_box.get("exc"), EngineDeadError)
        assert not client.utility_results

        with pytest.raises(EngineDeadError):
            client.call_utility("sleep", 1)
        assert not client.utility_results
    finally:
        _cleanup_sync(client, engine_in, engine_out, ctx)


def test_sync_utility_fails_on_decode_error_without_hanging_later_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, engine_in, engine_out, ctx = _make_sync_mp_client(monkeypatch)
    try:
        result_box: dict[str, BaseException] = {}

        def worker() -> None:
            try:
                client.call_utility("sleep", 1)
            except BaseException as exc:
                result_box["exc"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        _wait_for_sync_utility_in_flight(client, engine_in)

        engine_out.send_multipart([b"\xc1"])
        thread.join(timeout=2.0)
        assert not thread.is_alive(), "SyncMPClient.call_utility hung on decode error"
        assert isinstance(result_box.get("exc"), msgspec.DecodeError)
        assert not client.utility_results
        assert not client.resources.engine_dead

        with pytest.raises(msgspec.DecodeError):
            client.call_utility("sleep", 1)
        assert not client.utility_results
    finally:
        _cleanup_sync(client, engine_in, engine_out, ctx)


def test_sync_utility_and_get_output_wake_on_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, engine_in, engine_out, ctx = _make_sync_mp_client(monkeypatch)
    try:
        util_box: dict[str, BaseException] = {}
        out_box: dict[str, BaseException] = {}
        out_started = threading.Event()

        def util_worker() -> None:
            try:
                client.call_utility("sleep", 1)
            except BaseException as exc:
                util_box["exc"] = exc

        def out_worker() -> None:
            out_started.set()
            try:
                client.get_output()
            except BaseException as exc:
                out_box["exc"] = exc

        t_util = threading.Thread(target=util_worker, daemon=True)
        t_out = threading.Thread(target=out_worker, daemon=True)
        t_util.start()
        t_out.start()

        assert out_started.wait(timeout=2.0)
        _wait_for_sync_utility_in_flight(client, engine_in)

        client.shutdown()
        t_util.join(timeout=2.0)
        t_out.join(timeout=2.0)

        assert not t_util.is_alive(), "SyncMPClient.call_utility hung on shutdown"
        assert not t_out.is_alive(), "SyncMPClient.get_output hung on shutdown"
        assert isinstance(util_box.get("exc"), EngineDeadError)
        assert isinstance(out_box.get("exc"), EngineDeadError)
        assert not client.utility_results
    finally:
        _cleanup_sync(client, engine_in, engine_out, ctx)


def test_sync_utility_send_error_does_not_leak_call_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, engine_in, engine_out, ctx = _make_sync_mp_client(monkeypatch)
    try:
        client.shutdown()
        client.output_queue_thread.join(timeout=2.0)
        with pytest.raises((EngineDeadError, zmq.ZMQError)):
            client.call_utility("sleep", 1)
        assert not client.utility_results
    finally:
        _cleanup_sync(client, engine_in, engine_out, ctx)
