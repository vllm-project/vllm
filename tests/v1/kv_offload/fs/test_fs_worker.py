# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FSOffloadingWorker._submit_io block_indices handling."""

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from unittest.mock import MagicMock

import numpy as np
import pytest

from vllm.v1.kv_offload.base import DevicePointers, make_offload_key
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
from vllm.v1.kv_offload.fs.worker import FileOp, FSOffloadingWorker


def _keys(n: int):
    return [make_offload_key(f"k{i}".encode().ljust(8, b"\0"), 0) for i in range(n)]


class _DoneCompletion:
    """Already-done IOCompletion for tests."""

    def done(self) -> bool:
        return True

    def result(self, timeout=None) -> None:
        return None


class RecordingFSWorker(FSOffloadingWorker):
    """Concrete FSOffloadingWorker that records I/O ops instead of doing I/O."""

    def __init__(self, blocks_per_file: int):
        mapper = FileMapper(
            root_dir="/tmp/test",
            model_name="test",
            tokens_per_hash=16,
            blocks_per_file=blocks_per_file,
            tp_size=1,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            rank=0,
            dtype="float16",
        )
        super().__init__(file_mapper=mapper, blocks_per_file=blocks_per_file)
        self.recorded: list[tuple[str, list[FileOp]]] = []

    def submit_io(self, file_ops, is_store, ready_event):
        self.recorded.extend(file_ops)
        return [_DoneCompletion() for _ in file_ops]


def _make_device_ptrs(
    n_blocks: int,
    n_data_refs: int,
    block_size: int,
    block_indices: tuple[int, ...],
) -> DevicePointers:
    """Build a single-group DevicePointers with sequential fake pointers."""
    n_ops = n_blocks * n_data_refs
    ptrs = np.arange(1000, 1000 + n_ops, dtype=np.uint64) * block_size
    sizes = np.full(n_ops, block_size, dtype=np.uint64)
    return DevicePointers(
        ptrs=ptrs,
        sizes=sizes,
        group_block_counts=(n_blocks,),
        group_data_ref_counts=(n_data_refs,),
        block_indices=block_indices,
    )


def test_offset_within_single_file(monkeypatch):
    """blocks_per_file=3, block_indices=(1,), 2 blocks → 1 file at positions 1,2."""
    import torch

    monkeypatch.setattr(torch, "Event", lambda: MagicMock(record=MagicMock()))

    worker = RecordingFSWorker(blocks_per_file=3)
    block_size = 64
    device_ptrs = _make_device_ptrs(
        n_blocks=2, n_data_refs=1, block_size=block_size, block_indices=(1,)
    )
    keys = _keys(1)

    completions, total_bytes = worker._submit_io(device_ptrs, keys, is_store=True)
    for c in completions:
        c.result()

    assert len(worker.recorded) == 1
    _, ops = worker.recorded[0]
    assert len(ops) == 2
    # file offsets should be at positions 1 and 2, not 0 and 1
    assert ops[0].file_offset == 1 * block_size
    assert ops[1].file_offset == 2 * block_size


def test_offset_spanning_two_files(monkeypatch):
    """blocks_per_file=3, block_indices=(2,), 3 blocks → 2 files.

    First file: 1 block at position 2.
    Second file: 2 blocks at positions 0,1.
    """
    import torch

    monkeypatch.setattr(torch, "Event", lambda: MagicMock(record=MagicMock()))

    worker = RecordingFSWorker(blocks_per_file=3)
    block_size = 64
    device_ptrs = _make_device_ptrs(
        n_blocks=3, n_data_refs=1, block_size=block_size, block_indices=(2,)
    )
    keys = _keys(2)

    completions, total_bytes = worker._submit_io(device_ptrs, keys, is_store=True)
    for c in completions:
        c.result()

    assert len(worker.recorded) == 2

    # First file: 1 block at file position 2
    _, ops0 = worker.recorded[0]
    assert len(ops0) == 1
    assert ops0[0].file_offset == 2 * block_size

    # Second file: 2 blocks at file positions 0,1
    _, ops1 = worker.recorded[1]
    assert len(ops1) == 2
    assert ops1[0].file_offset == 0 * block_size
    assert ops1[1].file_offset == 1 * block_size


def _submit_store_with_completions(monkeypatch, completions):
    import torch

    monkeypatch.setattr(torch, "Event", lambda: MagicMock(record=MagicMock()))

    class CompletionFSWorker(RecordingFSWorker):
        def __init__(self, blocks_per_file):
            super().__init__(blocks_per_file)
            self.closed_resources = []

        def submit_io(self, file_ops, is_store, ready_event):
            return completions

        def shutdown_dispatch(self):
            self.closed_resources.append("dispatch")

        def shutdown_backend(self):
            self.closed_resources.append("backend")

    worker = CompletionFSWorker(blocks_per_file=1)
    device_ptrs = _make_device_ptrs(2, 1, 64, (0,))
    assert worker.submit_store(7, device_ptrs, FSLoadStoreSpec(_keys(2)))
    return worker


@pytest.mark.parametrize("shutdown", [False, True], ids=["wait", "shutdown"])
def test_failed_wait_drains_remaining_io_before_releasing_source(monkeypatch, shutdown):
    """A failed file must not leave another file still reading the source KV."""
    waiting = threading.Event()

    class PendingIO(Future):
        def result(self, timeout=None):
            waiting.set()
            return super().result(timeout)

    failed: Future[None] = Future()
    failed.set_exception(OSError("offload store ran out of space"))
    pending = PendingIO()
    worker = _submit_store_with_completions(monkeypatch, [failed, pending])
    with ThreadPoolExecutor(max_workers=1) as executor:
        operation = worker.shutdown if shutdown else lambda: worker.wait({7})
        wait_result = executor.submit(operation)
        try:
            assert waiting.wait(timeout=5), "wait stopped at the first failed I/O"
            assert not wait_result.done()
            assert worker.get_finished() == []
            pending.set_result(None)
            wait_result.result(timeout=5)
        finally:
            if not pending.done():
                pending.set_result(None)

    results = worker.get_finished()
    expected = [] if shutdown else [(7, False)]
    assert [(result.job_id, result.success) for result in results] == expected
    assert worker.get_finished() == []
    worker.shutdown()


def test_wait_remembers_failure_after_completion_consumes_error(monkeypatch):
    """Polling must still report failure when the backend consumes its error."""

    class ConsumedErrorIO:
        def __init__(self):
            self.error = OSError("store failed")

        def done(self):
            return True

        def result(self, timeout=None):
            error, self.error = self.error, None
            if error is not None:
                raise error

    worker = _submit_store_with_completions(monkeypatch, [ConsumedErrorIO()])
    worker.wait({7})
    results = worker.get_finished()
    assert [(result.job_id, result.success) for result in results] == [(7, False)]
    assert worker.get_finished() == []
    worker.shutdown()


@pytest.mark.parametrize("shutdown", [False, True], ids=["wait", "shutdown"])
def test_wait_does_not_swallow_error_without_io_completion(monkeypatch, shutdown):
    """A device error that leaves I/O unsettled must preserve the source fence."""

    class UnsettledIO:
        def __init__(self):
            self.completed = False

        def done(self):
            return self.completed

        def result(self, timeout=None):
            if not self.completed:
                raise RuntimeError("cannot prove I/O completed")

    completion = UnsettledIO()
    worker = _submit_store_with_completions(monkeypatch, [completion])
    with pytest.raises(RuntimeError, match="cannot prove I/O completed"):
        if shutdown:
            worker.shutdown()
        else:
            worker.wait({7})
    assert worker.get_finished() == []
    assert worker.closed_resources == []

    completion.completed = True
    results = worker.get_finished()
    assert [(result.job_id, result.success) for result in results] == [(7, False)]
    worker.shutdown()
    assert worker.closed_resources == ["dispatch", "backend"]
