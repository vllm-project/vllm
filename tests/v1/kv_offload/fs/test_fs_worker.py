# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FSOffloadingWorker._submit_io block_indices handling and the
store helpers shared by the FS backends."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from vllm.v1.kv_offload.base import DevicePointers, make_offload_key
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs import worker as fs_worker
from vllm.v1.kv_offload.fs.worker import (
    FileOp,
    FSOffloadingWorker,
    new_temp_path,
    publish_temp_file,
)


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


def test_new_temp_path_skips_existing_file(tmp_path):
    """File names are content hashes, so an existing file is not stored
    again; otherwise the temp file sits next to the final path."""
    existing = tmp_path / "existing.bin"
    existing.write_bytes(b"x")
    assert new_temp_path(str(existing)) is None
    final = tmp_path / "sub" / "new.bin"
    tmp = new_temp_path(str(final))
    assert tmp is not None and tmp.startswith(f"{final}_") and tmp.endswith(".tmp")
    assert final.parent.is_dir() and not final.exists()


@pytest.mark.parametrize("error", [None, FileExistsError, PermissionError])
def test_publish_temp_file(tmp_path, monkeypatch, error):
    """A temp file is renamed into place. A shared filesystem that refuses
    the rename with EEXIST already holds the block from another writer, so
    the temp file is dropped; any other error is raised to the caller."""
    final, tmp = tmp_path / "b.bin", tmp_path / "b.bin_1.tmp"
    tmp.write_bytes(b"new")
    if error is not None:
        final.write_bytes(b"old")

        def replace(src, dst):
            raise error(src)

        monkeypatch.setattr(fs_worker.os, "replace", replace)
    if error is PermissionError:
        with pytest.raises(PermissionError):
            publish_temp_file(str(tmp), str(final))
        return
    publish_temp_file(str(tmp), str(final))
    assert final.read_bytes() == (b"new" if error is None else b"old")
    assert not tmp.exists()
