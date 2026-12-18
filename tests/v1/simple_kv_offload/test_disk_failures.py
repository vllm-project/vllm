# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A failing disk copy is reported, and the IO thread survives it.

The disk backend runs one thread per direction. A raise inside a slot used to
propagate out of the loop and end the thread, so every later copy of that kind
silently never completed. The loops now record the failure and complete the
item; the worker turns the record into `invalid_block_ids` (loads) or a dropped
transfer (stores).
"""

import queue
from types import SimpleNamespace

import pytest

from vllm.v1.simple_kv_offload import disk_backend as db
from vllm.v1.simple_kv_offload.copy_backend import CopyFailures
from vllm.v1.simple_kv_offload.disk_backend import DiskBackend


class _Event:
    """Stands in for a torch stream event; records only."""

    def __init__(self) -> None:
        self.recorded = False
        self.synchronized = False

    def record(self, stream: object) -> None:
        self.recorded = True

    def synchronize(self) -> None:
        self.synchronized = True


class _Stream:
    def wait_event(self, event: object) -> None:
        pass


def make_backend() -> DiskBackend:
    """A backend with only the state the copy loops touch."""
    backend = DiskBackend.__new__(DiskBackend)
    backend._failures = CopyFailures()
    backend._load_queue = queue.SimpleQueue()
    backend._store_queue = queue.SimpleQueue()
    return backend


@pytest.fixture
def no_device(monkeypatch):
    monkeypatch.setattr(db.current_platform, "set_device", lambda device: None)


def test_a_failed_load_is_reported_and_the_thread_survives(monkeypatch, no_device):
    backend = make_backend()
    calls: list[list[int]] = []

    def do_load(src_blocks, dst_blocks, stream):
        calls.append(list(dst_blocks))
        if len(calls) == 1:
            raise OSError("Short read")

    monkeypatch.setattr(backend, "_do_load", do_load)
    monkeypatch.setattr(db, "torch", SimpleNamespace(Event=_Event))

    events: list[tuple[int, object]] = []
    backend._load_queue.put(([0], [7, 8], 3, events, None))
    backend._load_queue.put(([0], [9], 4, events, None))
    backend._load_queue.put(None)
    backend._load_loop("cpu", _Stream())

    # The thread outlived the raise and copied the next item.
    assert calls == [[7, 8], [9]]
    assert backend.take_load_failures() == {7, 8}
    assert backend.take_failed_load_events() == {3}
    # Both items completed, so no waiter is left hanging.
    assert [idx for idx, _ in events] == [3, 4]
    # The drains are copy-and-clear.
    assert backend.take_load_failures() == set()
    assert backend.take_failed_load_events() == set()


def test_a_failed_store_is_reported_and_the_thread_survives(monkeypatch, no_device):
    backend = make_backend()

    def do_store(src_blocks, dst_blocks, stream):
        raise OSError("Short write")

    monkeypatch.setattr(backend, "_do_store", do_store)
    monkeypatch.setattr(db, "torch", SimpleNamespace(Event=_Event))

    events: list[tuple[int, object]] = []
    backend._store_queue.put(([1, 2], [0], 5, events, None))
    backend._store_queue.put(None)
    backend._store_loop("cpu", _Stream())

    # Against the event, not the disk slots: the manager must drop the whole
    # transfer instead of caching part of it.
    assert backend.take_store_failures() == {5}
    assert [idx for idx, _ in events] == [5]
    assert backend.take_store_failures() == set()


def test_a_failed_slot_still_synchronises_queued_dma(monkeypatch):
    backend = make_backend()
    backend._load_params = object()
    backend._num_buffer_slots = 2
    backend._total_block_bytes = 16

    created: list[_Event] = []

    def make_event() -> _Event:
        event = _Event()
        created.append(event)
        return event

    copied: list[int] = []

    def readv(buf_slot: int, offset: int) -> None:
        if buf_slot == 1:
            raise OSError("Short read")

    monkeypatch.setattr(db, "torch", SimpleNamespace(Event=make_event))
    monkeypatch.setattr(db, "copy_blocks", lambda src, dst, params: copied.extend(dst))
    monkeypatch.setattr(backend, "_readv_slot", readv)

    with pytest.raises(OSError):
        backend._do_load([0, 1, 2, 3], [10, 11, 12, 13], _Stream())

    # Slot 0's DMA was still in flight when slot 1 raised. The caller reports
    # these blocks invalid, so it must wait for that DMA before they are reused.
    assert copied == [10]
    assert len(created) == 1
    assert created[0].synchronized

    # The failure is the caller's to classify; the backend itself recorded
    # nothing, so a slot raise is never mistaken for a landed copy.
    assert backend.take_load_failures() == set()
