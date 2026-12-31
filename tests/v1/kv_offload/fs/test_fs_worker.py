# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the filesystem offloading worker base classes."""

import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    DevicePointers,
    make_offload_key,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs import worker as fs_worker
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
from vllm.v1.kv_offload.fs.worker import (
    FileIOResult,
    FileOp,
    FSOffloadingWorker,
    ThreadPoolFSWorker,
)


def _keys(n: int):
    return [make_offload_key(f"k{i}".encode().ljust(8, b"\0"), 0) for i in range(n)]


class _DoneCompletion:
    """Already-done IOCompletion for tests."""

    def done(self) -> bool:
        return True

    def result(self, timeout=None) -> None:
        return None


def _make_kv_caches(pages=(4,), refs=((0, 4),), group_0_refs=()) -> CanonicalKVCaches:
    return CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(torch.empty(0), page) for page in pages],
        group_data_refs=[
            [CanonicalKVCacheRef(*ref) for ref in group_refs]
            for group_refs in (group_0_refs, refs)
        ],
    )


class RecordingFSWorker(FSOffloadingWorker):
    """Concrete FSOffloadingWorker that records I/O ops instead of doing I/O."""

    def __init__(
        self, blocks_per_file: int, pages=(64,), refs=((0, 64),), group_0_refs=()
    ):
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
            kv_cache_layout="LBNHC",
        )
        kv_caches = _make_kv_caches(pages, refs, group_0_refs)
        super().__init__(
            file_mapper=mapper, blocks_per_file=blocks_per_file, kv_caches=kv_caches
        )
        self.recorded: list[tuple[str, list[FileOp]]] = []

    def submit_io(self, file_ops, is_store, ready_event):
        self.recorded.extend(file_ops)
        return [_DoneCompletion() for _ in file_ops]


def test_store_preserves_layers_with_different_page_sizes(monkeypatch):
    monkeypatch.setattr(torch, "Event", lambda: MagicMock(record=MagicMock()))
    # Tensor 1 comes first in the group, and its 6144-byte pages are padded to 8192
    worker = RecordingFSWorker(2, pages=(4096, 8192), refs=((1, 6144), (0, 4096)))
    ptrs = _make_device_ptrs(2, 2, 6144, 0)
    ptrs.sizes[2:] = 4096
    worker.submit_store(1, [(ptrs, FSLoadStoreSpec(_keys(1)))])

    [(_, ops)] = worker.recorded
    assert [op.file_offset for op in ops] == [8192, 16384, 0, 4096]


def _make_device_ptrs(
    n_blocks: int,
    n_data_refs: int,
    block_size: int,
    block_index: int,
    group_idx: int = 1,
) -> DevicePointers:
    """Build DevicePointers for one group, with sequential fake pointers."""
    n_ops = n_blocks * n_data_refs
    ptrs = np.arange(1000, 1000 + n_ops, dtype=np.uint64) * block_size
    sizes = np.full(n_ops, block_size, dtype=np.uint64)
    return DevicePointers(
        group_idx=group_idx,
        ptrs=ptrs,
        sizes=sizes,
        num_blocks=n_blocks,
        block_index=block_index,
    )


def test_offset_within_single_file(monkeypatch):
    """blocks_per_file=3, block_index=1, 2 blocks → 1 file at positions 1,2."""
    monkeypatch.setattr(torch, "Event", lambda: MagicMock(record=MagicMock()))

    worker = RecordingFSWorker(blocks_per_file=3)
    block_size = 64
    device_ptrs = _make_device_ptrs(
        n_blocks=2, n_data_refs=1, block_size=block_size, block_index=1
    )
    keys = _keys(1)

    groups = [(device_ptrs, FSLoadStoreSpec(keys))]
    completions, total_bytes = worker._submit_io(groups, is_store=True)
    for c in completions:
        c.result()

    assert len(worker.recorded) == 1
    _, ops = worker.recorded[0]
    assert len(ops) == 2
    # file offsets should be at positions 1 and 2, not 0 and 1
    assert ops[0].file_offset == 1 * block_size
    assert ops[1].file_offset == 2 * block_size


def test_offset_spanning_two_files(monkeypatch):
    """blocks_per_file=3, block_index=2, 3 blocks → 2 files.

    First file: 1 block at position 2.
    Second file: 2 blocks at positions 0,1.
    """
    monkeypatch.setattr(torch, "Event", lambda: MagicMock(record=MagicMock()))

    worker = RecordingFSWorker(blocks_per_file=3)
    block_size = 64
    device_ptrs = _make_device_ptrs(
        n_blocks=3, n_data_refs=1, block_size=block_size, block_index=2
    )
    keys = _keys(2)

    groups = [(device_ptrs, FSLoadStoreSpec(keys))]
    completions, total_bytes = worker._submit_io(groups, is_store=True)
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


def test_groups_write_to_their_own_files(monkeypatch):
    """Each KV group has its own keys, block size and position in its first file."""
    import torch

    monkeypatch.setattr(torch, "Event", lambda: MagicMock(record=MagicMock()))

    worker = RecordingFSWorker(
        2, pages=(64, 32), refs=((1, 32),), group_0_refs=((0, 64),)
    )
    keys = _keys(3)
    groups = [
        (_make_device_ptrs(4, 1, 64, 0, group_idx=0), FSLoadStoreSpec(keys[:2])),
        (_make_device_ptrs(1, 1, 32, 1), FSLoadStoreSpec(keys[2:])),
    ]
    _, total_bytes = worker._submit_io(groups, is_store=True)

    assert total_bytes == 4 * 64 + 32
    paths, ops = zip(*worker.recorded)
    assert list(paths) == [worker._file_mapper.get_file_name(key) for key in keys]
    assert [[op.file_offset for op in file_ops] for file_ops in ops] == [
        [0, 64],
        [0, 64],
        [2 * 64 + 32],  # After the row of the first tensor.
    ]


_OP = FileOp(device_ptr=0, size_bytes=4, file_offset=4)
_FULL = b"12345678"
_SHORT = b"12345"


class PosixFSWorker(ThreadPoolFSWorker):
    """ThreadPoolFSWorker that writes zeros and discards reads."""

    def __init__(self):
        self.mapper = MagicMock()
        super().__init__(
            file_mapper=self.mapper,
            blocks_per_file=2,
            kv_caches=_make_kv_caches(),
            max_io_threads=1,
        )
        self.before_read: Callable[[], None] = lambda: None

    def write_block(self, file_path: str, ops: list[FileOp]) -> int:
        try:
            with open(file_path, "xb") as f:
                return sum(
                    os.pwrite(f.fileno(), bytes(op.size_bytes), op.file_offset)
                    for op in ops
                )
        except FileExistsError:
            return 0

    def read_block(self, file_path: str, ops: list[FileOp]) -> None:
        with open(file_path, "rb") as f:
            self.before_read()
            for op in ops:
                if len(os.pread(f.fileno(), op.size_bytes, op.file_offset)) < (
                    op.size_bytes
                ):
                    raise RuntimeError("short read")


@pytest.fixture
def posix_worker() -> Iterator[PosixFSWorker]:
    worker = PosixFSWorker()
    yield worker
    worker.shutdown()


@pytest.mark.parametrize(
    "second, expected", [(FileIOResult(2, 5, num_bytes=64), 7.0), (None, 90.0)]
)
def test_backend_transfer_time_requires_all_timings(monkeypatch, second, expected):
    clock = MagicMock()
    clock.perf_counter.side_effect = [10.0, 100.0]
    monkeypatch.setattr(fs_worker, "time", clock)
    monkeypatch.setattr(fs_worker.torch, "Event", MagicMock())
    worker = RecordingFSWorker(blocks_per_file=1)
    first, last = Future(), Future()
    first.set_result(FileIOResult(4, 9, num_bytes=64))
    last.set_result(second)
    monkeypatch.setattr(worker, "submit_io", MagicMock(return_value=[first, last]))

    worker.submit_load(1, [(_make_device_ptrs(2, 1, 64, 0), FSLoadStoreSpec(_keys(2)))])
    [result] = worker.get_finished()
    assert result.success
    assert result.transfer_time == expected
    assert result.transfer_size == 128


def test_store_counts_only_written_bytes(posix_worker, tmp_path, monkeypatch):
    monkeypatch.setattr(torch, "Event", torch.cpu.Event)
    a, b, c = _keys(3)
    posix_worker.mapper.get_file_name.side_effect = lambda k: str(tmp_path / k.hex())
    ptrs = _make_device_ptrs(3, 1, 4, 0)

    for job_id, (batch, expected) in enumerate(
        [([a, b], 12), ([a, c], 4), ([a, b], 0)]
    ):
        posix_worker.submit_store(job_id, [(ptrs, FSLoadStoreSpec(batch))])
        posix_worker.wait({job_id})
        [result] = posix_worker.get_finished()
        assert result.success
        assert result.transfer_size == expected


def test_transfer_time_ends_at_last_io_not_poll(posix_worker, tmp_path, monkeypatch):
    path = tmp_path / "block.bin"
    path.write_bytes(_FULL)
    posix_worker.mapper.get_file_name.return_value = str(path)
    clock = MagicMock()
    monkeypatch.setattr(fs_worker, "time", clock)
    ready_event = MagicMock()
    monkeypatch.setattr(fs_worker.torch, "Event", lambda: ready_event)
    clock.perf_counter.return_value = 0.0

    # The first read waits 3s for the device. Only the two 2s reads count.
    def wait_for_device():
        clock.perf_counter.return_value = max(clock.perf_counter.return_value, 3.0)

    ready_event.synchronize.side_effect = wait_for_device

    def before_read():
        assert clock.perf_counter.return_value >= 3.0
        clock.perf_counter.return_value += 2.0

    posix_worker.before_read = before_read
    ptrs = _make_device_ptrs(4, 1, 4, 0)
    posix_worker.submit_load(1, [(ptrs, FSLoadStoreSpec(_keys(2)))])
    posix_worker.wait({1})
    clock.perf_counter.return_value = 100.0
    [result] = posix_worker.get_finished()
    assert result.success
    assert result.transfer_time == 4.0
    assert result.transfer_size == 16


@pytest.mark.parametrize("is_store", [False, True], ids=["load", "store"])
def test_transfer_time_spans_overlapping_files(monkeypatch, is_store):
    clock = MagicMock()
    clock.perf_counter.return_value = 2.0
    monkeypatch.setattr(fs_worker, "time", clock)
    monkeypatch.setattr(fs_worker.torch, "Event", MagicMock())
    started = threading.Barrier(2, timeout=10)
    release_first = threading.Event()

    class ParallelFSWorker(ThreadPoolFSWorker):
        def submit_io(self, file_ops, is_store, ready_event):
            completions = super().submit_io(file_ops, is_store, ready_event)
            # Both files start at 2; the second finishes at 5 before submission returns.
            completions[1].result(timeout=10)
            return completions

        def read_block(self, file_path, ops):
            started.wait()
            if file_path == "first":
                assert release_first.wait(timeout=10)
            else:
                clock.perf_counter.return_value = 5.0

        def write_block(self, file_path, ops):
            self.read_block(file_path, ops)
            return sum(op.size_bytes for op in ops)

    mapper = MagicMock()
    mapper.get_file_name.side_effect = ["first", "second"]
    worker = ParallelFSWorker(
        mapper, blocks_per_file=1, kv_caches=_make_kv_caches(), max_io_threads=2
    )
    ptrs = _make_device_ptrs(2, 1, 4, 0)
    spec = FSLoadStoreSpec(_keys(2))
    try:
        if is_store:
            worker.submit_store(1, [(ptrs, spec)])
        else:
            worker.submit_load(1, [(ptrs, spec)])

        assert worker.get_finished() == []
        clock.perf_counter.return_value = 9.0
        release_first.set()
        if is_store:
            worker.make_compute_wait({1})
        else:
            worker.wait({1})

        clock.perf_counter.return_value = 100.0
        [result] = worker.get_finished()
        assert result.success
        assert result.transfer_time == 7.0
        assert result.transfer_size == 8
        assert worker.get_finished() == []
    finally:
        release_first.set()
        worker.shutdown()


def _load(worker: ThreadPoolFSWorker, path) -> None:
    [completion] = worker.submit_io([(str(path), [_OP])], False, MagicMock())
    completion.result()


def test_failed_load_removes_short_file(posix_worker, tmp_path, monkeypatch):
    """Stores skip existing files, so a short one must go for the block to be
    stored again."""
    path = tmp_path / "block.bin"
    path.write_bytes(_SHORT)
    warning = MagicMock()
    monkeypatch.setattr(fs_worker.logger, "warning", warning)

    with pytest.raises(RuntimeError, match="short read"):
        _load(posix_worker, path)
    assert not path.exists()
    assert warning.call_args.args[1:] == (str(path),)


def test_failed_load_keeps_full_file(posix_worker, tmp_path):
    """A read error on a file of the right size is not proof of corruption."""
    path = tmp_path / "block.bin"
    path.write_bytes(_FULL)
    posix_worker.before_read = MagicMock(side_effect=RuntimeError("read failed"))

    with pytest.raises(RuntimeError, match="read failed"):
        _load(posix_worker, path)
    assert path.read_bytes() == _FULL


def test_failed_load_keeps_file_replaced_during_read(posix_worker, tmp_path):
    """Another process may store the block again while the short file is read."""
    path = tmp_path / "block.bin"
    path.write_bytes(_SHORT)
    replacement = tmp_path / "block.tmp"
    replacement.write_bytes(_FULL)
    posix_worker.before_read = lambda: os.replace(replacement, path)

    with pytest.raises(RuntimeError, match="short read"):
        _load(posix_worker, path)
    assert path.read_bytes() == _FULL


def test_failed_removal_is_logged_and_keeps_read_error(
    posix_worker, tmp_path, monkeypatch
):
    path = tmp_path / "block.bin"
    path.write_bytes(_SHORT)
    error = PermissionError("not allowed")
    monkeypatch.setattr(fs_worker.os, "remove", MagicMock(side_effect=error))
    warning = MagicMock()
    monkeypatch.setattr(fs_worker.logger, "warning", warning)

    with pytest.raises(RuntimeError, match="short read"):
        _load(posix_worker, path)
    assert warning.call_args.args[1:] == (str(path), error)


def test_missing_file_raises_without_warning(posix_worker, tmp_path, monkeypatch):
    warning = MagicMock()
    monkeypatch.setattr(fs_worker.logger, "warning", warning)

    with pytest.raises(FileNotFoundError):
        _load(posix_worker, tmp_path / "block.bin")
    warning.assert_not_called()


class _ControlledCompletion:
    """IOCompletion that blocks in result() until released, or raises."""

    def __init__(
        self,
        *,
        error: Exception | None = None,
        on_wait: Callable[[], None] | None = None,
    ) -> None:
        self._error = error
        self._on_wait = on_wait
        self._done = error is not None
        self.waited = False

    def done(self) -> bool:
        return self._done

    def result(self, timeout: float | None = None) -> None:
        if self._on_wait is not None:
            self._on_wait()
        self._done = True
        self.waited = True
        if self._error is not None:
            raise self._error


class _ScriptedFSWorker(RecordingFSWorker):
    """FSOffloadingWorker returning scripted completions and recording teardown."""

    def __init__(self, completion_batches: list[list[_ControlledCompletion]]) -> None:
        super().__init__(blocks_per_file=1)
        self._batches = iter(completion_batches)
        self.events: list[str] = []

    def submit_io(self, file_ops, is_store, ready_event):
        self.recorded.extend(file_ops)
        return next(self._batches)

    def shutdown_dispatch(self) -> None:
        self.events.append("shutdown_dispatch")

    def shutdown_backend(self) -> None:
        self.events.append("shutdown_backend")


@pytest.mark.parametrize("separate_job", [False, True])
def test_wait_drains_remaining_completions_before_raising(
    monkeypatch, separate_job: bool
):
    """A failed completion must not let wait() return while other I/O runs."""
    import torch

    monkeypatch.setattr(torch, "Event", lambda: MagicMock(record=MagicMock()))
    pending_started = threading.Event()
    release_pending = threading.Event()
    pending_finished = threading.Event()

    def block_pending() -> None:
        pending_started.set()
        assert release_pending.wait(timeout=10)
        pending_finished.set()

    failed = _ControlledCompletion(error=RuntimeError("Read failed"))
    pending = _ControlledCompletion(on_wait=block_pending)

    if separate_job:
        worker = _ScriptedFSWorker([[failed], [pending]])
        worker.submit_load(
            1, [(_make_device_ptrs(1, 1, 64, 0), FSLoadStoreSpec(_keys(1)))]
        )
        worker.submit_load(
            2, [(_make_device_ptrs(1, 1, 64, 0), FSLoadStoreSpec(_keys(1)))]
        )
        job_ids = {1, 2}
    else:
        worker = _ScriptedFSWorker([[failed, pending]])
        worker.submit_load(
            1, [(_make_device_ptrs(2, 1, 64, 0), FSLoadStoreSpec(_keys(2)))]
        )
        job_ids = {1}

    with ThreadPoolExecutor(max_workers=1) as executor:
        wait_future: Future[None] = executor.submit(worker.wait, job_ids)
        try:
            assert pending_started.wait(timeout=10)
            assert not wait_future.done()
        finally:
            release_pending.set()
        with pytest.raises(RuntimeError, match="Read failed"):
            wait_future.result(timeout=10)

    assert pending_finished.is_set()
    assert pending.waited


def test_shutdown_drains_remaining_io_after_failed_transfer(monkeypatch):
    """shutdown() must await all in-flight transfers and tear down cleanly
    even when an unpolled transfer failed."""
    import torch

    monkeypatch.setattr(torch, "Event", lambda: MagicMock(record=MagicMock()))
    failed = _ControlledCompletion(error=OSError(28, "No space left on device"))
    same_job_pending = _ControlledCompletion()
    other_job_pending = _ControlledCompletion()

    worker = _ScriptedFSWorker([[failed, same_job_pending], [other_job_pending]])
    same_job_pending._on_wait = lambda: worker.events.append("same_job_finished")
    other_job_pending._on_wait = lambda: worker.events.append("other_job_finished")

    worker.submit_store(
        1, [(_make_device_ptrs(2, 1, 64, 0), FSLoadStoreSpec(_keys(2)))]
    )
    worker.submit_store(
        2, [(_make_device_ptrs(1, 1, 64, 0), FSLoadStoreSpec(_keys(1)))]
    )

    worker.shutdown()

    assert same_job_pending.waited
    assert other_job_pending.waited
    assert worker.events == [
        "same_job_finished",
        "other_job_finished",
        "shutdown_dispatch",
        "shutdown_backend",
    ]
    assert worker.get_finished() == []

    # Second shutdown is a clean no-op.
    worker.shutdown()
