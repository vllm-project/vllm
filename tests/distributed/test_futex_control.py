# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""vllm._shm_wait's Endpoint: publication across processes, readable(), the
control's geometry check, a reader's linger, and the wait counters of stats() (a
diagnostic)."""

import math
import multiprocessing
import struct
import threading
import time
from multiprocessing import shared_memory

import pytest
from vllm._shm_wait import Endpoint

from vllm.distributed.device_communicators.shm_utils import attach_shared_memory

CAPACITY = 4
STRIDE = 128


def native_reader(name, readers, rank, count, connection):
    """Consume `count` slots in another process and check their order."""
    shm = attach_shared_memory(name)
    endpoint = None
    try:
        endpoint = Endpoint(shm.buf, readers, CAPACITY, rank, False, STRIDE)
        connection.send("ready")
        payload = 128 + readers * STRIDE
        for sequence in range(count):
            index = endpoint.acquire(timeout=30)
            if struct.unpack_from("Q", shm.buf, payload + index * 8)[0] != sequence:
                raise AssertionError("shared payload published out of order")
            endpoint.release()
        connection.send(("complete", count))
    except BaseException as error:
        connection.send(("error", type(error).__name__, str(error)))
    finally:
        del endpoint
        shm.close()
        connection.close()


@pytest.mark.parametrize("readers", [1, 4])
def test_publication_reaches_every_reader_process(readers):
    ctx = multiprocessing.get_context("spawn")
    count = 64
    payload = 128 + readers * STRIDE
    shm = shared_memory.SharedMemory(create=True, size=payload + CAPACITY * 8)
    writer = Endpoint(shm.buf, readers, CAPACITY, -1, True, STRIDE)
    pipes, processes = [], []
    try:
        for rank in range(readers):
            parent, child = ctx.Pipe()
            process = ctx.Process(
                target=native_reader, args=(shm.name, readers, rank, count, child)
            )
            process.start()
            child.close()
            pipes.append(parent)
            processes.append(process)
        for pipe in pipes:
            # Each reader imports vllm, and with it torch, before it is ready.
            assert pipe.poll(60), "reader startup did not complete"
            assert pipe.recv() == "ready"
        for sequence in range(count):
            index = writer.acquire(timeout=30)
            struct.pack_into("Q", shm.buf, payload + index * 8, sequence)
            writer.release()
        for pipe, process in zip(pipes, processes):
            assert pipe.poll(30), "reader completion did not arrive"
            assert pipe.recv() == ("complete", count)
            process.join(30)
            assert process.exitcode == 0
    finally:
        writer.cancel()
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(5)
        for pipe in pipes:
            pipe.close()
        del writer
        shm.close()
        shm.unlink()


@pytest.fixture
def shm():
    shm = shared_memory.SharedMemory(create=True, size=128 + STRIDE + CAPACITY * 8)
    yield shm
    shm.unlink()
    shm.close()


@pytest.fixture
def ring(shm):
    """A writer and one reader endpoint; torn down before `shm` closes."""
    endpoints = [
        Endpoint(shm.buf, 1, CAPACITY, rank, rank < 0, STRIDE) for rank in (-1, 0)
    ]
    yield endpoints
    endpoints.clear()


def publish(writer):
    writer.acquire(timeout=30)
    writer.release()


def wait_until(condition, what):
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, f"{what} never registered its wait"
        time.sleep(0.001)


def start(target):
    """Run `target` in a thread; its result or exception lands in the list."""
    result = []

    def run():
        try:
            result.append(target())
        except BaseException as error:
            result.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    return thread, result


def test_deadline_unregisters_the_waiter(ring):
    _, reader = ring
    with pytest.raises(TimeoutError):
        reader.acquire(timeout=0.02)
    assert reader.snapshot()["reader_waiters"] == 0


def test_readable_neither_reserves_nor_consumes(ring):
    writer, reader = ring
    assert not reader.readable()
    writer.acquire(timeout=0)
    writer.release(False)  # An aborted write publishes nothing.
    assert not reader.readable()
    publish(writer)
    assert reader.readable()
    assert reader.readable()
    assert reader.acquire(timeout=0) == 0
    reader.release()
    assert not reader.readable()


def test_readable_requires_an_idle_reader(ring):
    writer, reader = ring
    with pytest.raises(RuntimeError, match="idle reader"):
        writer.readable()
    publish(writer)
    reader.acquire(timeout=0)
    with pytest.raises(RuntimeError, match="idle reader"):
        reader.readable()
    reader.release()


def test_mismatched_geometry_cannot_attach(shm, ring):
    """A second creator, or a reader with another capacity, is refused and
    leaves the live control as it was."""
    with pytest.raises(ValueError):
        Endpoint(shm.buf, 1, CAPACITY, 0, True, STRIDE)
    with pytest.raises(ValueError):
        Endpoint(shm.buf, 1, CAPACITY - 1, 0, False, STRIDE)
    writer, _ = ring
    assert writer.snapshot()["published"] == 0


def test_acquire_of_a_ready_slot_makes_no_system_call(ring):
    writer, reader = ring
    publish(writer)
    reader.acquire(timeout=30)
    reader.release()
    stats = reader.stats()
    assert (stats["fast"], stats["parks"]) == (1, 0)


def test_publication_without_a_waiter_makes_no_wake(ring):
    writer, _ = ring
    publish(writer)
    stats = writer.stats()
    assert (stats["wakes"], stats["wakes_skipped"]) == (0, 1)


def test_publication_wakes_a_waiting_reader(ring):
    writer, reader = ring
    thread, result = start(lambda: (reader.acquire(timeout=30), reader.release()))
    wait_until(lambda: reader.snapshot()["reader_waiters"] == 1, "the reader")
    publish(writer)
    thread.join(30)
    assert result == [(0, None)]
    reader_stats, writer_stats = reader.stats(), writer.stats()
    assert writer_stats["wakes"] == 1
    assert (reader_stats["waits"], reader_stats["fast"]) == (1, 0)
    # Parked and woken, or saw the publication on its recheck.
    assert reader_stats["parks"] + reader_stats["recheck_ready"] >= 1
    assert reader_stats["woken"] == reader_stats["parks"]


def test_acknowledgement_wakes_a_parked_writer(ring):
    writer, reader = ring
    for _ in range(CAPACITY):  # Fill the ring: nothing is consumed yet.
        publish(writer)
    thread, result = start(lambda: (writer.acquire(timeout=30), writer.release()))
    wait_until(lambda: writer.snapshot()["writer_waiting"] == 1, "the writer")
    reader.acquire(timeout=30)
    reader.release()  # Frees the oldest slot: the writer must wake now.
    thread.join(30)
    assert result == [(0, None)]
    reader_stats, writer_stats = reader.stats(), writer.stats()
    assert reader_stats["wakes"] == 1
    assert writer_stats["timeouts"] == 0
    # Parked and woken, or saw the free slot on its recheck.
    assert writer_stats["parks"] + writer_stats["recheck_ready"] >= 1
    assert writer_stats["woken"] == writer_stats["parks"]


def test_a_deadline_counts_one_timeout_without_work(ring):
    _, reader = ring
    with pytest.raises(TimeoutError):
        reader.acquire(timeout=0.05)
    stats = reader.stats()
    assert (stats["timeouts"], stats["timeouts_with_work"]) == (1, 0)


def test_linger_caps_only_its_first_parks(ring):
    """Endpoint.acquire(linger=N, every=S): a reader caps its first N parks at S
    seconds each, inside its own bounded wait. Two 20 ms slices here, then one
    park to the caller's own deadline."""
    _, reader = ring
    with pytest.raises(TimeoutError):
        reader.acquire(timeout=0.3, linger=2, every=0.02)
    stats = reader.stats()
    assert (stats["linger_slices"], stats["timeouts"]) == (2, 1)
    assert stats["parks"] >= 3
    assert reader.linger_left() == 0


def test_each_linger_slice_lasts_every_seconds(ring):
    # Slices end at about 40 and 80 ms. A third would end after the 110 ms
    # deadline, so the reader parks to the deadline. Each slice lasts at least
    # 40 ms, so at most 2 fit; a late timer can leave 1.
    _, reader = ring
    with pytest.raises(TimeoutError):
        reader.acquire(timeout=0.11, linger=8, every=0.04)
    stats = reader.stats()
    assert stats["linger_slices"] in (1, 2)
    assert stats["timeouts"] == 1
    assert reader.linger_left() == 8 - stats["linger_slices"]


def test_a_publication_ends_a_linger_slice_at_once(ring):
    writer, reader = ring
    thread, result = start(
        lambda: (reader.acquire(timeout=30, linger=1, every=1.0), reader.release())
    )
    wait_until(lambda: reader.snapshot()["reader_waiters"] == 1, "the reader")
    started = time.monotonic()
    publish(writer)
    thread.join(30)
    assert result == [(0, None)]
    assert time.monotonic() - started < 0.5  # Not the 1 s slice.
    assert reader.stats()["linger_slices"] == 0


def test_only_a_reader_lingers_and_its_arguments_are_checked(ring):
    writer, reader = ring
    with pytest.raises(RuntimeError, match="only a reader"):
        writer.acquire(timeout=0, linger=1, every=0.01)
    for linger, every in ((9, 0.01), (1, 0.0), (1, -0.01), (1, 1.5), (1, math.nan)):
        with pytest.raises(ValueError):
            reader.acquire(timeout=0, linger=linger, every=every)
    assert reader.stats()["waits"] == 0  # Refused before waiting.
