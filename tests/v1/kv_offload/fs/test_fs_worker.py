# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FSOffloadingWorker._submit_io block_indices handling."""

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

    completions, total_bytes = worker._submit_io(
        device_ptrs, keys, is_store=True, wait_for_compute=True
    )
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

    completions, total_bytes = worker._submit_io(
        device_ptrs, keys, is_store=True, wait_for_compute=True
    )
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


@pytest.mark.parametrize("wait_for_compute", [True, False])
def test_submit_store_and_load_pass_the_wait_flag(monkeypatch, wait_for_compute):
    """Both public entry points reach submit_io; a load always waits."""
    import torch

    recorded_events = []

    def _event():
        event = MagicMock()
        event.record = MagicMock()
        recorded_events.append(event)
        return event

    monkeypatch.setattr(torch, "Event", _event)

    worker = RecordingFSWorker(blocks_per_file=3)
    device_ptrs = _make_device_ptrs(
        n_blocks=1, n_data_refs=1, block_size=64, block_indices=(0,)
    )
    spec = FSLoadStoreSpec(_keys(1))

    assert worker.submit_store(1, device_ptrs, spec, wait_for_compute=wait_for_compute)
    assert worker.submit_load(2, spec, device_ptrs)

    assert len(worker.recorded) == 2
    assert len(recorded_events) == 2
    if wait_for_compute:
        recorded_events[0].record.assert_called_once()
    else:
        # A copy that needs no order hands the I/O threads an event that was
        # never recorded, which reads as complete.
        recorded_events[0].record.assert_not_called()
    # A load orders its device writes after pending compute writes.
    recorded_events[1].record.assert_called_once()
