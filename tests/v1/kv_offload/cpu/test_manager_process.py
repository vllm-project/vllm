# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import atexit
import logging
import multiprocessing
import os
import signal
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from functools import partial
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Event
from pathlib import Path
from typing import Any, TypeVar

import pytest
from typing_extensions import override

from vllm.config.logging import LoggingConfig
from vllm.logger import configure_logging
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    ConfigInfoMapping,
    LookupResult,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu import manager_process
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.manager_process import (
    ManagerEndpoint,
    ManagerProcessClient,
    ManagerProcessError,
    SharedManagerProcess,
)
from vllm.v1.kv_offload.cpu.pool import create_cpu_offloading_clients

_R = TypeVar("_R")

_TIMEOUT_S = 60.0
_A = make_offload_key(b"a", 0)
_B = make_offload_key(b"b", 0)
_ON_COMPUTE = StoreTrigger.ON_COMPUTE

StartClient = Callable[[Callable[[], OffloadingManager]], ManagerProcessClient]


class _GatedManager(CPUOffloadingManager):
    """Its lookups wait until the test opens the gate."""

    def __init__(self, gate: Event, entered: Event | None = None):
        super().__init__(num_chunks=1)
        self._gate = gate
        self._entered = entered

    @override
    def lookup(self, *args, **kwargs) -> Sequence[LookupResult]:
        if self._entered is not None:
            self._entered.set()
        assert self._gate.wait(_TIMEOUT_S)
        return super().lookup(*args, **kwargs)


class _SlowManager(CPUOffloadingManager):
    """Takes 10 ms for a call."""

    @override
    def on_workers_ready(self) -> None:
        time.sleep(0.01)


class _LockedManager(CPUOffloadingManager):
    """Has a real lock, and reports whether it is held."""

    def __init__(self):
        super().__init__(num_chunks=1)
        self._lock = threading.Lock()

    @property
    def lock(self) -> threading.Lock:
        return self._lock

    @override
    def config_info(self) -> Sequence[ConfigInfoMapping]:
        return [{"locked": self._lock.locked()}]


class _LogLevelManager(CPUOffloadingManager):
    """Reports the log level of its process."""

    @override
    def config_info(self) -> Sequence[ConfigInfoMapping]:
        return [{"level": logging.getLogger("vllm").getEffectiveLevel()}]


class _ExitingManager(CPUOffloadingManager):
    """Ends its process in the middle of a lookup."""

    @override
    def lookup(self, *args, **kwargs) -> Sequence[LookupResult]:
        os._exit(3)


class _InvalidManager(CPUOffloadingManager):
    """Its lookups return a result of the wrong type."""

    @override
    def lookup(self, *args, **kwargs) -> Any:
        return [None]


class _FailingShutdownManager(CPUOffloadingManager):
    @override
    def shutdown(self) -> None:
        # A slow interpreter teardown must not hide the manager's exit code.
        atexit.register(threading.Event().wait, _TIMEOUT_S)
        raise RuntimeError("manager cleanup failed")


class _RecordingManager(CPUOffloadingManager):
    """Appends the calls that a test cannot see from the client to a file."""

    def __init__(self, path: Path, blocker: Connection | None = None):
        super().__init__(num_chunks=1)
        self._path = path
        self._blocker = blocker

    def _record(self, name: str) -> None:
        with self._path.open("a") as file:
            file.write(f"{name}\n")

    @override
    def on_workers_ready(self) -> None:
        self._record("on_workers_ready")
        if self._blocker is not None:
            self._blocker.poll(_TIMEOUT_S)

    @override
    def shutdown(self) -> None:
        self._record("shutdown")


class _KeyView(Sequence[OffloadKey]):
    """A lazy view, as the connector passes to on_request_keys()."""

    def __init__(self, keys: list[OffloadKey]):
        self._keys = keys

    def __getitem__(self, index):
        return self._keys[index]

    def __len__(self) -> int:
        return len(self._keys)


@pytest.fixture
def start_client() -> Iterator[StartClient]:
    clients: list[ManagerProcessClient] = []

    def start(make_manager: Callable[[], OffloadingManager]) -> ManagerProcessClient:
        clients.append(ManagerProcessClient(make_manager))
        return clients[-1]

    yield start
    for client in clients:
        client.shutdown()


def client_process() -> BaseProcess:
    """The child of the test's only client."""
    children = multiprocessing.active_children()
    (child,) = [child for child in children if child.name == "OffloadingManager"]
    return child


def run_in_process(target: Callable[[], None]) -> None:
    process = multiprocessing.get_context("spawn").Process(target=target)
    process.start()
    try:
        process.join(_TIMEOUT_S)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        process.close()


def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + _TIMEOUT_S
    while not condition():
        assert time.monotonic() < deadline, "Timed out"
        time.sleep(0.001)


def result_of(client: ManagerProcessClient, future: Future[_R]) -> _R:
    def is_answered() -> bool:
        client.poll()
        return future.done()

    wait_until(is_answered)
    return future.result()


def complete(client: ManagerProcessClient, transfer: CompletedTransfer) -> StepResult:
    context = StepEndContext([transfer])
    return result_of(client, client.submit(OffloadingManager.on_step_end, context))


def store(
    client: ManagerProcessClient, key: OffloadKey, ctx: ReqContext
) -> tuple[list[int], StepResult]:
    """Store one chunk; return its slot and the result of the completing step."""
    client.submit(OffloadingManager.on_new_request, ctx)
    output = result_of(
        client,
        client.submit(
            OffloadingManager.prepare_store, [key], [16], ctx, trigger=_ON_COMPUTE
        ),
    )
    assert output is not None and output.keys_to_store == [key]
    step = complete(client, CompletedTransfer([key], [16], ctx, _ON_COMPUTE))
    assert isinstance(output.store_spec, CPULoadStoreSpec)
    return output.store_spec.chunk_ids.tolist(), step


def can_store(client: ManagerProcessClient, key: OffloadKey) -> bool:
    output = result_of(
        client,
        client.submit(
            OffloadingManager.prepare_store,
            [key],
            [16],
            ReqContext("can-store"),
            trigger=_ON_COMPUTE,
        ),
    )
    assert output is not None
    return output.keys_to_store == [key]


@contextmanager
def shared_clients(
    make_managers: Callable[[], Sequence[OffloadingManager]],
) -> Generator[tuple[ManagerProcessClient, ManagerProcessClient], None, None]:
    with ExitStack() as cleanup:
        group = SharedManagerProcess(2, make_managers)
        cleanup.callback(group.shutdown)
        first, second = group.endpoints
        a = ManagerProcessClient(first)
        cleanup.callback(a.shutdown)
        b = ManagerProcessClient(second)
        cleanup.callback(b.shutdown)
        yield a, b


_one_slot = partial(create_cpu_offloading_clients, num_clients=2, num_chunks=1)


def _offer(
    client: ManagerProcessClient, ctx: ReqContext, key: OffloadKey
) -> PrepareStoreOutput:
    offer = client.submit(
        OffloadingManager.prepare_store, [key], [16], ctx, trigger=_ON_COMPUTE
    )
    result = result_of(client, offer)
    assert result is not None
    return result


def _publish_in_peer(endpoint: ManagerEndpoint) -> None:
    client = ManagerProcessClient(endpoint)
    try:
        ctx = ReqContext("same")
        client.submit(OffloadingManager.on_new_request, ctx)
        assert _offer(client, ctx, _A).keys_to_store == [_A]
        # Close without polling the final call. It must arrive before shutdown.
        transfer = CompletedTransfer([_A], [16], ctx, _ON_COMPUTE)
        client.submit(OffloadingManager.on_step_end, StepEndContext([transfer]))
    finally:
        client.shutdown()


def test_shared_manager_serves_clients_in_different_processes():
    with ExitStack() as cleanup:
        group = SharedManagerProcess(2, _one_slot)
        cleanup.callback(group.shutdown)
        reader, writer = group.endpoints
        client = ManagerProcessClient(reader)
        cleanup.callback(client.shutdown)
        ctx = ReqContext("same")
        client.submit(OffloadingManager.on_new_request, ctx)
        run_in_process(partial(_publish_in_peer, writer))
        hit = client.submit(OffloadingManager.lookup, [_A], ctx)
        assert list(result_of(client, hit)) == [LookupResult.HIT]
        commit = client.submit(OffloadingManager.commit_hits, [_A], [16], ctx)
        hits = result_of(client, commit)
        assert hits is not None and hits.readable
        load = client.submit(OffloadingManager.prepare_load, [_A], [16], ctx)
        spec = result_of(client, load)
        assert isinstance(spec, CPULoadStoreSpec) and spec.chunk_ids.tolist() == [0]
        complete(client, CompletedTransfer([_A], [16], ctx, None))
        assert _offer(client, ctx, _B).evicted_keys == [_A]


def test_shared_manager_keeps_peer_pins_through_an_empty_step_and_finish():
    with shared_clients(_one_slot) as (a, b):
        ctx = ReqContext("same")
        store(a, _A, ctx)
        b.submit(OffloadingManager.on_new_request, ctx)
        commit = a.submit(OffloadingManager.commit_hits, [_A], [16], ctx)
        assert result_of(a, commit) is not None
        b.submit(OffloadingManager.on_schedule_end, ScheduleEndContext((), (), ()))
        b.submit(OffloadingManager.on_request_finished, ctx)
        b.submit(OffloadingManager.on_new_request, ctx)
        assert _offer(b, ctx, _B).keys_to_retry == [_B]
        a.shutdown()
        assert _offer(b, ctx, _B).keys_to_store == [_B]


def test_shared_manager_reserves_completion_and_cancel_capacity_per_client():
    with shared_clients(_one_slot) as (a, b):
        ctx = ReqContext("same")
        for client in (a, b):
            client.submit(OffloadingManager.on_new_request, ctx)
        assert _offer(a, ctx, _A).keys_to_store == [_A]
        while a.try_submit(OffloadingManager.lookup, [_A], ctx) is not None:
            pass
        peer = b.try_submit(OffloadingManager.lookup, [_A], ctx)
        assert peer is not None
        assert list(result_of(b, peer)) == [LookupResult.HIT_PENDING]
        assert _offer(b, ctx, _A).keys_to_store == []
        transfer = CompletedTransfer([_A], [16], ctx, _ON_COMPUTE)
        a.submit(OffloadingManager.on_step_end, StepEndContext([transfer]))
        commit = a.submit(OffloadingManager.commit_hits, [_A], [16], ctx)
        finish = a.submit(OffloadingManager.on_request_finished, ctx)
        result_of(a, finish)
        assert commit.result(timeout=0) is not None
        assert _offer(b, ctx, _B).evicted_keys == [_A]


def _gated_pair(gate: Event, entered: Event) -> list[OffloadingManager]:
    return [_GatedManager(gate, entered), CPUOffloadingManager(1)]


def test_shared_manager_accepts_calls_while_the_child_is_busy():
    ctx = multiprocessing.get_context("spawn")
    gate, entered = ctx.Event(), ctx.Event()
    with shared_clients(partial(_gated_pair, gate, entered)) as (a, b):
        try:
            lookup = a.submit(OffloadingManager.lookup, [_A], ReqContext("a"))
            assert entered.wait(_TIMEOUT_S)
            a.poll()
            assert not lookup.done()
            other = b.submit(OffloadingManager.config_info)
            b.poll()
            assert not other.done()
        finally:
            gate.set()
        assert result_of(b, other) == [{}]
        assert list(result_of(a, lookup)) == [LookupResult.MISS]


def test_shared_manager_rejects_reset_without_disrupting_peers():
    with shared_clients(_one_slot) as (a, b):
        ctx = ReqContext("writer")
        store(a, _A, ctx)
        with pytest.raises(RuntimeError, match="cannot reset"):
            b.submit(OffloadingManager.reset_cache)
        for client in (a, b):
            lookup = client.submit(OffloadingManager.lookup, [_A], ctx)
            assert list(result_of(client, lookup)) == [LookupResult.HIT]


def test_shared_manager_failure_reaches_an_idle_peer():
    with shared_clients(_one_slot) as (a, b):
        ctx = ReqContext("missing")
        a.submit(OffloadingManager.on_new_request, ctx)
        load = a.submit(OffloadingManager.prepare_load, [_A], [16], ctx)
        with pytest.raises(ManagerProcessError, match="not found in cache"):
            result_of(a, load)

        def poll_peer() -> bool:
            b.poll()
            return False

        with pytest.raises(ManagerProcessError, match="not found in cache"):
            wait_until(poll_peer)
        with pytest.raises(ManagerProcessError, match="not found in cache"):
            b.submit(OffloadingManager.config_info)


def test_shared_manager_exit_fails_pending_calls_on_both_channels():
    ctx = multiprocessing.get_context("spawn")
    gate, entered = ctx.Event(), ctx.Event()
    with shared_clients(partial(_gated_pair, gate, entered)) as (a, b):
        first = a.submit(OffloadingManager.lookup, [_A], ReqContext("a"))
        assert entered.wait(_TIMEOUT_S)
        second = b.submit(OffloadingManager.config_info)
        child = client_process()
        child.kill()
        child.join(_TIMEOUT_S)
        for client, call in ((a, first), (b, second)):
            with pytest.raises(ManagerProcessError, match="exited"):
                client.poll()
            with pytest.raises(ManagerProcessError, match="exited"):
                call.result(timeout=0)


def _recording_pair(path: Path) -> list[OffloadingManager]:
    return [_RecordingManager(path / name) for name in ("a", "b")]


def test_shared_manager_closes_only_the_departing_view(tmp_path):
    with shared_clients(partial(_recording_pair, tmp_path)) as (a, b):
        a.submit(OffloadingManager.on_workers_ready)
        a.shutdown()
        assert (tmp_path / "a").read_text().split() == ["on_workers_ready", "shutdown"]
        assert not (tmp_path / "b").exists()
        b.submit(OffloadingManager.on_workers_ready)
    for name in ("a", "b"):
        assert (tmp_path / name).read_text().split() == ["on_workers_ready", "shutdown"]


def test_shared_manager_startup_failure_before_all_clients_join():
    others = set(multiprocessing.active_children())
    group = SharedManagerProcess(3, _one_slot)
    try:
        with pytest.raises(ManagerProcessError, match="Expected 3 managers, got 2"):
            ManagerProcessClient(group.endpoints[1])
    finally:
        group.shutdown()
        group.shutdown()
    assert set(multiprocessing.active_children()) == others


def test_chunk_is_stored_loaded_and_evicted_in_the_child(start_client):
    client = start_client(partial(CPUOffloadingManager, 1, enable_events=True))
    ctx = ReqContext("load")
    slot, _ = store(client, _A, ReqContext("store"))

    lookup = client.submit(OffloadingManager.lookup, [_A, _B], ctx)
    assert list(result_of(client, lookup)) == [LookupResult.HIT, LookupResult.MISS]
    commit = client.submit(OffloadingManager.commit_hits, [_A], [16], ctx)
    committed = result_of(client, commit)
    assert committed is not None and committed.readable
    load = result_of(
        client, client.submit(OffloadingManager.prepare_load, [_A], [16], ctx)
    )
    assert isinstance(load, CPULoadStoreSpec) and load.chunk_ids.tolist() == slot
    assert not can_store(client, _B)

    complete(client, CompletedTransfer([_A], [16], ctx, trigger=None))
    reused_slot, step = store(client, _B, ReqContext("evict"))
    assert reused_slot == slot
    assert [(event.keys, event.removed) for event in step.events] == [
        ([_A], True),
        ([_B], False),
    ]


def test_request_invalidation_takes_effect_before_the_next_lookup(start_client):
    client = start_client(partial(CPUOffloadingManager, 1))
    action = KvHintAction("a", "cpu.invalidate", "1.0", {"scope": "request"})
    ctx = ReqContext("store", kv_hints=KvHintsEnvelope("0.1", "m", [action]))
    store(client, _A, ctx)

    reader = ReqContext("reader")
    before = client.submit(OffloadingManager.lookup, [_A], reader)
    client.submit(OffloadingManager.on_request_finished, ctx)
    after = client.submit(OffloadingManager.lookup, [_A], reader)
    assert list(result_of(client, before)) == [LookupResult.HIT]
    assert list(result_of(client, after)) == [LookupResult.MISS]


def test_finish_releases_a_commit_whose_reply_was_not_read(start_client):
    client = start_client(partial(CPUOffloadingManager, 1))
    ctx = ReqContext("aborted")
    store(client, _A, ReqContext("store"))
    client.submit(OffloadingManager.commit_hits, [_A], [16], ctx)
    client.submit(OffloadingManager.on_request_finished, ctx)
    assert can_store(client, _B)


def test_finish_of_an_old_request_keeps_the_commit_of_one_reusing_its_id(start_client):
    client = start_client(partial(CPUOffloadingManager, 1))
    ctx = ReqContext("reused")
    store(client, _A, ReqContext("store"))
    client.submit(OffloadingManager.commit_hits, [_A], [16], ctx)
    client.submit(OffloadingManager.on_request_finished, ctx)
    client.submit(OffloadingManager.on_new_request, ctx)
    client.submit(OffloadingManager.commit_hits, [_A], [16], ctx)
    assert not can_store(client, _B)


def test_result_with_many_slots_is_complete(start_client):
    """An array this large travels outside the encoded message."""
    client = start_client(partial(CPUOffloadingManager, 1000))
    keys = [make_offload_key(i.to_bytes(4, "big"), 0) for i in range(1000)]
    future = client.submit(
        OffloadingManager.prepare_store,
        keys,
        range(16, 16 * len(keys) + 1, 16),
        ReqContext("req"),
        trigger=_ON_COMPUTE,
    )
    output = result_of(client, future)
    assert output is not None and output.keys_to_store == keys
    assert isinstance(output.store_spec, CPULoadStoreSpec)
    assert output.store_spec.chunk_ids.tolist() == list(range(1000))


def test_arguments_are_copied_on_submit(start_client):
    gate = multiprocessing.get_context("spawn").Event()
    client = start_client(partial(_GatedManager, gate))
    keys = [_A, _B]
    lookup = client.submit(OffloadingManager.lookup, _KeyView(keys), ReqContext("req"))
    keys.clear()
    gate.set()
    assert list(result_of(client, lookup)) == [LookupResult.MISS] * 2


def test_busy_child_refuses_only_optional_calls(start_client):
    gate = multiprocessing.get_context("spawn").Event()
    client = start_client(partial(_GatedManager, gate))
    ctx = ReqContext("req")
    lookups = []
    while lookup := client.try_submit(OffloadingManager.lookup, [_A], ctx):
        lookups.append(lookup)
    assert lookups
    finish = client.submit(OffloadingManager.on_request_finished, ctx)
    client.poll()
    assert not any(lookup.done() or lookup.cancel() for lookup in lookups)

    gate.set()
    result_of(client, finish)
    for lookup in lookups:
        assert list(lookup.result(timeout=0)) == [LookupResult.MISS]
    assert client.try_submit(OffloadingManager.lookup, [_A], ctx) is not None


def test_submit_at_capacity_collects_an_available_reply(start_client, monkeypatch):
    monkeypatch.setattr(manager_process, "_MAX_CALLS", 32)
    client = start_client(partial(CPUOffloadingManager, 1))
    calls = [client.submit(OffloadingManager.config_info) for _ in range(32)]
    # Wait for a reply at the client without consuming it. The next submit
    # must collect it to make room for the lookup.
    assert client._socket.poll(int(_TIMEOUT_S * 1000))
    assert not calls[0].done()

    lookup = client.submit(OffloadingManager.lookup, [_A], ReqContext("req"))
    assert calls[0].result(timeout=0) == [{}]
    assert list(result_of(client, lookup)) == [LookupResult.MISS]


def test_failure_in_a_done_callback_ends_poll(start_client, monkeypatch):
    monkeypatch.setattr(manager_process, "_MAX_CALLS", 2)
    client = start_client(partial(CPUOffloadingManager, 1))
    first = client.submit(OffloadingManager.config_info)
    second = client.submit(OffloadingManager.on_workers_ready)
    errors = []

    def refill(_):
        client.submit(OffloadingManager.on_workers_ready)
        try:
            client.submit(OffloadingManager.on_workers_ready)
        except ManagerProcessError as error:
            errors.append(str(error))

    first.add_done_callback(refill)
    with pytest.raises(ManagerProcessError) as failure:
        result_of(client, first)
    assert errors == [str(failure.value)]
    assert first.result(timeout=0) == [{}]
    assert str(second.exception(timeout=0)) == str(failure.value)


def test_too_many_unanswered_calls_count_as_a_failure(start_client):
    gate = multiprocessing.get_context("spawn").Event()
    client = start_client(partial(_GatedManager, gate))
    lookup = client.submit(OffloadingManager.lookup, [_A], ReqContext("req"))
    errors = []

    def retry(_):
        try:
            client.try_submit(OffloadingManager.on_workers_ready)
        except ManagerProcessError as error:
            errors.append(str(error))

    lookup.add_done_callback(retry)
    with pytest.raises(ManagerProcessError, match="pending calls") as failure:
        for _ in range(100_000):
            client.submit(OffloadingManager.on_workers_ready)
    gate.set()
    assert errors == [str(failure.value)]
    with pytest.raises(ManagerProcessError, match="pending calls"):
        client.poll()


def test_child_that_never_answers_counts_as_a_failure(start_client, monkeypatch):
    gate = multiprocessing.get_context("spawn").Event()
    client = start_client(partial(_GatedManager, gate))
    monkeypatch.setattr(manager_process, "_REPLY_TIMEOUT_S", 0.1)
    lookup = client.submit(OffloadingManager.lookup, [_A], ReqContext("req"))
    with pytest.raises(ManagerProcessError, match="did not answer a call"):
        result_of(client, lookup)
    with pytest.raises(ManagerProcessError, match="did not answer a call"):
        lookup.result(timeout=0)
    gate.set()


def test_reply_timeout_is_for_one_answer(start_client, monkeypatch):
    """A long queue that keeps moving is not a failure."""
    client = start_client(partial(_SlowManager, 1))
    monkeypatch.setattr(manager_process, "_REPLY_TIMEOUT_S", 2.0)
    calls = [client.submit(OffloadingManager.on_workers_ready) for _ in range(300)]
    result_of(client, calls[-1])


def test_each_call_holds_the_manager_lock(start_client):
    client = start_client(_LockedManager)
    info = client.submit(OffloadingManager.config_info)
    assert result_of(client, info) == [{"locked": True}]


def test_error_in_the_child_fails_every_later_call(start_client):
    client = start_client(partial(CPUOffloadingManager, 1))
    load = client.submit(OffloadingManager.prepare_load, [_A], [16], ReqContext("req"))
    with pytest.raises(ManagerProcessError, match="not found in cache"):
        result_of(client, load)
    with pytest.raises(ManagerProcessError, match="not found in cache"):
        client.poll()
    with pytest.raises(ManagerProcessError, match="not found in cache"):
        client.submit(OffloadingManager.on_workers_ready)
    with pytest.raises(ManagerProcessError, match="not found in cache"):
        client.try_submit(OffloadingManager.lookup, [_A], ReqContext("req"))
    client.shutdown()
    with pytest.raises(ManagerProcessError, match="not found in cache"):
        client.poll()


def test_reply_that_cannot_be_decoded_counts_as_a_failure(start_client):
    client = start_client(partial(_InvalidManager, 1))
    lookup = client.submit(OffloadingManager.lookup, [_A], ReqContext("req"))
    with pytest.raises(ManagerProcessError, match="cannot be decoded"):
        result_of(client, lookup)
    with pytest.raises(ManagerProcessError, match="cannot be decoded"):
        lookup.result(timeout=0)
    with pytest.raises(ManagerProcessError, match="cannot be decoded"):
        client.poll()


def test_exit_of_the_child_is_reported(start_client, caplog_vllm):
    client = start_client(partial(_ExitingManager, 1))
    lookup = client.submit(OffloadingManager.lookup, [_A], ReqContext("req"))
    with pytest.raises(ManagerProcessError, match="exited with code 3"):
        result_of(client, lookup)
    client.shutdown()
    assert "during shutdown" not in caplog_vllm.text


def test_submit_after_the_child_was_killed_reports_the_exit_code(start_client):
    client = start_client(partial(CPUOffloadingManager, 1))
    child = client_process()
    child.kill()
    child.join(_TIMEOUT_S)

    def is_refused() -> bool:
        client.submit(OffloadingManager.on_workers_ready)
        return False

    with pytest.raises(ManagerProcessError, match="exit code -9"):
        wait_until(is_refused)


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_group_signal_does_not_stop_the_child(start_client, signum):
    """The engine may still need to drain requests after a group signal."""
    client = start_client(partial(CPUOffloadingManager, 1))
    child = client_process()
    assert child.pid is not None
    os.kill(child.pid, signum)
    lookup = client.submit(OffloadingManager.lookup, [_A], ReqContext("req"))
    assert list(result_of(client, lookup)) == [LookupResult.MISS]


def test_child_loads_the_plugins_that_register_cache_policies(
    start_client, tmp_path, monkeypatch
):
    (tmp_path / "policy_plugin.py").write_text(
        "from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory\n"
        "def register():\n"
        "    CachePolicyFactory.register_cache_policy(\n"
        "        'plugin', 'vllm.v1.kv_offload.cpu.policies.lru', 'LRUCachePolicy')\n"
    )
    dist_info = tmp_path / "policy_plugin-1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Name: policy_plugin\nVersion: 1\n")
    (dist_info / "entry_points.txt").write_text(
        "[vllm.general_plugins]\npolicy_plugin = policy_plugin:register\n"
    )
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setenv("VLLM_PLUGINS", "policy_plugin")
    client = start_client(partial(CPUOffloadingManager, 1, cache_policy="plugin"))
    lookup = client.submit(OffloadingManager.lookup, [_A], ReqContext("req"))
    assert list(result_of(client, lookup)) == [LookupResult.MISS]


def _check_child_log_level() -> None:
    configure_logging(LoggingConfig(log_level="ERROR"))
    client = ManagerProcessClient(partial(_LogLevelManager, 1))
    try:
        info = client.submit(OffloadingManager.config_info)
        assert result_of(client, info) == [{"level": logging.ERROR}]
    finally:
        client.shutdown()


def test_child_logs_with_the_configuration_of_the_engine():
    # Configuring logging replaces handlers for the whole process.
    run_in_process(_check_child_log_level)


def test_failed_start_reports_the_cause_and_leaves_no_process():
    make_manager = partial(CPUOffloadingManager, 1, cache_policy="missing")
    others = set(multiprocessing.active_children())
    with pytest.raises(ManagerProcessError, match="missing"):
        ManagerProcessClient(make_manager)
    assert set(multiprocessing.active_children()) == others


def test_running_client_leaves_no_socket_file(start_client, monkeypatch):
    # tmp_path can exceed the length limit of a socket path.
    with tempfile.TemporaryDirectory() as directory:
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", directory)
        client = start_client(partial(CPUOffloadingManager, 1))
        assert os.listdir(directory) == []
        lookup = client.submit(OffloadingManager.lookup, [_A], ReqContext("req"))
        assert list(result_of(client, lookup)) == [LookupResult.MISS]


@pytest.mark.parametrize("poll_reply", [True, False], ids=["reply", "shutdown"])
def test_shutdown_from_done_callback(start_client, poll_reply):
    """Both poll and shutdown complete futures and run their callbacks inline."""
    client = start_client(partial(CPUOffloadingManager, 1))
    child = client_process()
    lookup = client.submit(OffloadingManager.lookup, [_A], ReqContext("req"))
    pending = client.submit(OffloadingManager.on_workers_ready)
    callback_returned = False

    def close(_):
        nonlocal callback_returned
        client.shutdown()
        callback_returned = True

    lookup.add_done_callback(close)
    if poll_reply:
        assert list(result_of(client, lookup)) == [LookupResult.MISS]
    else:
        client.shutdown()
        with pytest.raises(ManagerProcessError, match="was shut down"):
            lookup.result(timeout=0)
    assert callback_returned
    with pytest.raises(ManagerProcessError, match="was shut down"):
        pending.result(timeout=0)
    assert child not in multiprocessing.active_children()


def test_shutdown_serves_the_calls_already_sent(tmp_path, caplog_vllm):
    path = tmp_path / "calls"
    client = ManagerProcessClient(partial(_RecordingManager, path))
    child = client_process()
    ready = client.submit(OffloadingManager.on_workers_ready)
    client.shutdown()
    client.shutdown()
    assert path.read_text().split() == ["on_workers_ready", "shutdown"]
    assert child not in multiprocessing.active_children()
    assert "during shutdown" not in caplog_vllm.text
    assert "did not shut down" not in caplog_vllm.text
    with pytest.raises(ManagerProcessError, match="was shut down"):
        ready.result(timeout=0)
    with pytest.raises(ManagerProcessError, match="was shut down"):
        client.poll()


def test_client_reports_a_failed_shutdown_once(start_client, caplog_vllm):
    client = start_client(partial(_FailingShutdownManager, 1))
    child = client_process()
    client.shutdown()
    client.shutdown()
    assert child not in multiprocessing.active_children()
    assert caplog_vllm.text.count("exited with code 1 during shutdown") == 1


def _leave_client_open(path: Path) -> None:
    client = ManagerProcessClient(partial(_RecordingManager, path))
    result_of(client, client.submit(OffloadingManager.on_workers_ready))


def test_normal_process_exit_shuts_down_an_open_client(tmp_path):
    path = tmp_path / "calls"
    run_in_process(partial(_leave_client_open, path))
    assert path.read_text().split() == ["on_workers_ready", "shutdown"]


def _start_client_and_exit(path: Path, blocker: Connection | None = None) -> None:
    client = ManagerProcessClient(partial(_RecordingManager, path, blocker))
    ready = client.submit(OffloadingManager.on_workers_ready)
    if blocker is None:
        result_of(client, ready)
    else:
        wait_until(path.exists)
    os._exit(0)


def test_child_shuts_its_manager_down_when_the_client_process_dies(tmp_path):
    path = tmp_path / "calls"
    run_in_process(partial(_start_client_and_exit, path))
    wait_until(lambda: path.read_text().split() == ["on_workers_ready", "shutdown"])


def test_child_blocked_in_a_call_exits_when_the_client_process_dies(tmp_path):
    path = tmp_path / "calls"
    observer, blocker = multiprocessing.Pipe()
    with observer, blocker:
        run_in_process(partial(_start_client_and_exit, path, blocker))
        # Only the manager holds this end now. Its exit gives the observer EOF.
        blocker.close()
        assert observer.poll(10), "The blocked manager outlived its client"
        with pytest.raises(EOFError):
            observer.recv_bytes()
    assert path.read_text().split() == ["on_workers_ready"]
