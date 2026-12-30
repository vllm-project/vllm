# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the filesystem offloading worker base classes."""

import ctypes
import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.v1.kv_offload.conftest import make_offloading_config
from tests.v1.kv_offload.tiering.conftest import make_gqa_offloading_spec
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    _layer_mapping,
    _RankContext,
)
from vllm.utils.math_utils import round_down, round_up
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
    CompletedTransfer,
    CopyRun,
    DevicePointers,
    GPULoadStoreSpec,
    OffloadingWorker,
    ReqContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs import worker as fs_worker
from vllm.v1.kv_offload.fs.common import FileLayout, FSLoadStoreSpec, StoreFile
from vllm.v1.kv_offload.fs.manager import FSOffloadingManager
from vllm.v1.kv_offload.fs.spec import FSOffloadingSpec, map_pages_as_is
from vllm.v1.kv_offload.fs.worker import (
    FileOp,
    FileTiming,
    FSOffloadingWorker,
    ThreadPoolFSWorker,
)
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers
from vllm.v1.kv_offload.tiering.fs.io import batch_load_block
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec


def _keys(n: int):
    return [make_offload_key(f"k{i}".encode().ljust(8, b"\0"), 0) for i in range(n)]


class _DoneCompletion:
    """Already-done IOCompletion for tests."""

    def done(self) -> bool:
        return True

    def result(self, timeout=None) -> None:
        return None


def _make_kv_caches(pages=(4,), refs=((0, 4),)) -> CanonicalKVCaches:
    return CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(torch.empty(0), page) for page in pages],
        group_data_refs=[[], [CanonicalKVCacheRef(*ref) for ref in refs]],
    )


class _DoneEvent:
    """torch.Event that has completed, for a host without an accelerator."""

    def record(self) -> None: ...

    def synchronize(self) -> None: ...


class _FailedEvent(_DoneEvent):
    def synchronize(self) -> None:
        raise RuntimeError("device error")


class RecordingFSWorker(FSOffloadingWorker):
    """Concrete FSOffloadingWorker that records I/O ops instead of doing I/O."""

    def __init__(self, blocks_per_file: int, pages=(64,), refs=((0, 64),)):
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
        kv_caches = _make_kv_caches(pages, refs)
        super().__init__(
            file_mapper=mapper,
            blocks_per_file=blocks_per_file,
            file_layout=FileLayout(),
            kv_caches=map_pages_as_is(kv_caches),
        )
        self.recorded: list[tuple[StoreFile, list[FileOp]]] = []

    def submit_io(self, file_ops, is_store, ready_event):
        self.recorded.extend(file_ops)
        return [_DoneCompletion() for _ in file_ops]


def test_store_preserves_layers_with_different_page_sizes(monkeypatch):
    monkeypatch.setattr(torch, "Event", lambda: MagicMock(record=MagicMock()))
    # Tensor 1 comes first in the group, and its 6144-byte pages are padded to 8192
    worker = RecordingFSWorker(2, pages=(4096, 8192), refs=((1, 6144), (0, 4096)))
    ptrs = _make_device_ptrs(2, 2, 6144, (0,))
    ptrs.sizes[2:] = 4096
    worker.submit_store(1, ptrs, FSLoadStoreSpec(_keys(1)))

    [(_, ops)] = worker.recorded
    assert [op.file_offset for op in ops] == [8192, 16384, 0, 4096]


def _make_device_ptrs(
    n_blocks: int,
    n_data_refs: int,
    block_size: int,
    block_indices: tuple[int, ...],
) -> DevicePointers:
    """Build DevicePointers for group 1 only, with sequential fake pointers."""
    n_ops = n_blocks * n_data_refs
    ptrs = np.arange(1000, 1000 + n_ops, dtype=np.uint64) * block_size
    sizes = np.full(n_ops, block_size, dtype=np.uint64)
    return DevicePointers(
        ptrs=ptrs,
        sizes=sizes,
        group_block_counts=(0, n_blocks),
        group_data_ref_counts=(0, n_data_refs),
        block_indices=(0, *block_indices),
    )


def test_offset_within_single_file(monkeypatch):
    """blocks_per_file=3, block_indices=(1,), 2 blocks → 1 file at positions 1,2."""
    monkeypatch.setattr(torch, "Event", lambda: MagicMock(record=MagicMock()))

    worker = RecordingFSWorker(blocks_per_file=3)
    block_size = 64
    device_ptrs = _make_device_ptrs(
        n_blocks=2, n_data_refs=1, block_size=block_size, block_indices=(1,)
    )
    spec = FSLoadStoreSpec(_keys(1))

    completions, total_bytes = worker._submit_io(device_ptrs, spec, is_store=True)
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
    monkeypatch.setattr(torch, "Event", lambda: MagicMock(record=MagicMock()))

    worker = RecordingFSWorker(blocks_per_file=3)
    block_size = 64
    device_ptrs = _make_device_ptrs(
        n_blocks=3, n_data_refs=1, block_size=block_size, block_indices=(2,)
    )
    spec = FSLoadStoreSpec(_keys(2))

    completions, total_bytes = worker._submit_io(device_ptrs, spec, is_store=True)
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


def test_ranks_that_store_on_their_own_use_different_temp_files(tmp_path, monkeypatch):
    """With the same KV on each rank, all of them store the same file."""
    monkeypatch.setattr(torch, "Event", _DoneEvent)
    config = make_offloading_config(
        world_size=2, replicated_layout=True, extra_config={"root_dir": str(tmp_path)}
    )
    manager = FSOffloadingSpec(config).get_manager(None)
    output = manager.prepare_store(
        _keys(1), [16], ReqContext("r"), trigger=StoreTrigger.ON_COMPUTE
    )
    worker = RecordingFSWorker(blocks_per_file=1)
    for job_id in range(2):
        ptrs = _make_device_ptrs(1, 1, 64, (0,))
        worker.submit_store(job_id, ptrs, output.store_spec)
    manager.shutdown()

    [(first, _), (second, _)] = worker.recorded
    assert first.path == second.path and first.tmp_path != second.tmp_path


_OP = FileOp(device_ptr=0, size_bytes=4, file_offset=4)
_FULL = b"12345678"
_SHORT = b"12345"


class PosixFSWorker(ThreadPoolFSWorker):
    """ThreadPoolFSWorker that uses POSIX calls. It writes the low byte of an op's
    device pointer, and drops the data it reads."""

    def __init__(self, device, root_dir, extra_config, **kwargs):
        super().__init__(**kwargs, max_io_threads=1)
        self.before_read: Callable[[], None] = lambda: None

    def write_ops(self, file_path: str, ops: list[FileOp]) -> None:
        fd = os.open(file_path, os.O_CREAT | os.O_WRONLY)
        try:
            for op in ops:
                data = bytes([op.device_ptr & 0xFF]) * op.size_bytes
                os.pwrite(fd, data, op.file_offset)
        finally:
            os.close(fd)

    def read_block(self, file_path: str, ops: list[FileOp]) -> None:
        with open(file_path, "rb") as f:
            self.before_read()
            for op in ops:
                if len(os.pread(f.fileno(), op.size_bytes, op.file_offset)) < (
                    op.size_bytes
                ):
                    raise RuntimeError("short read")


def _make_spec(root_dir, rank: int, world_size: int) -> FSOffloadingSpec:
    config = make_offloading_config(
        worker_kv_bytes_per_block=4096,
        rank=rank,
        world_size=world_size,
        single_host=True,
        extra_config={
            "root_dir": str(root_dir),
            "fs_backend": "PosixFSWorker",
            "fs_backend_module_path": __name__,
        },
    )
    return FSOffloadingSpec(config)


def _make_posix_worker(
    root_dir, rank: int = 0, world_size: int = 1
) -> OffloadingWorker:
    # Without canonical_layout, the canonical mapping must not be used.
    mapping = CanonicalPageMapping(16, 8, (CopyRun(0, 8, 8, 1, 8, 8),), 1, 0, True)
    kv_caches = _make_kv_caches(pages=(8,), refs=((0, 8, mapping),))
    return _make_spec(root_dir, rank, world_size).get_worker(kv_caches)


def _store_as_rank(root_dir, rank: int, spec: FSLoadStoreSpec) -> bool:
    """Store a chunk as one of two ranks. Its KV is 8 times the byte rank + 1."""
    ptrs = _make_device_ptrs(1, 1, 8, (0,))
    ptrs.ptrs[:] = rank + 1
    worker = _make_posix_worker(root_dir, rank, world_size=2)
    worker.submit_store(1, ptrs, spec)
    worker.make_compute_wait({1})
    [result] = worker.get_finished()
    worker.shutdown()
    return result.success


@pytest.fixture
def posix_worker(tmp_path) -> Iterator[OffloadingWorker]:
    worker = _make_posix_worker(tmp_path)
    yield worker
    worker.shutdown()


@pytest.mark.parametrize("second, expected", [(FileTiming(2, 5), 7.0), (None, 90.0)])
def test_backend_transfer_time_requires_all_timings(monkeypatch, second, expected):
    clock = MagicMock()
    clock.perf_counter.side_effect = [10.0, 100.0]
    monkeypatch.setattr(fs_worker, "time", clock)
    monkeypatch.setattr(fs_worker.torch, "Event", MagicMock())
    worker = RecordingFSWorker(blocks_per_file=1)
    first, last = Future(), Future()
    first.set_result(FileTiming(4, 9))
    last.set_result(second)
    monkeypatch.setattr(worker, "submit_io", MagicMock(return_value=[first, last]))

    worker.submit_load(1, FSLoadStoreSpec(_keys(2)), _make_device_ptrs(2, 1, 64, (0,)))
    [result] = worker.get_finished()
    assert result.success
    assert result.transfer_time == expected


def test_transfer_time_ends_at_last_io_not_poll(posix_worker, tmp_path, monkeypatch):
    path = tmp_path / "block.bin"
    path.write_bytes(_FULL)
    monkeypatch.setattr(
        posix_worker._file_mapper, "get_file_name", lambda key: str(path)
    )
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
    ptrs = _make_device_ptrs(2, 1, 4, (0,))
    posix_worker.submit_load(1, FSLoadStoreSpec(_keys(2)), ptrs)
    posix_worker.wait({1})
    clock.perf_counter.return_value = 100.0
    [result] = posix_worker.get_finished()
    assert result.success
    assert result.transfer_time == 4.0


@pytest.mark.parametrize("is_store", [False, True], ids=["load", "store"])
def test_transfer_time_spans_overlapping_files(tmp_path, monkeypatch, is_store):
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
            if os.path.basename(file_path).startswith("first"):
                assert release_first.wait(timeout=10)
            else:
                clock.perf_counter.return_value = 5.0

        write_ops = read_block

    mapper = MagicMock()
    mapper.get_file_name.side_effect = [str(tmp_path / n) for n in ("first", "second")]
    worker = ParallelFSWorker(
        mapper,
        blocks_per_file=1,
        file_layout=FileLayout(),
        kv_caches=map_pages_as_is(_make_kv_caches()),
        max_io_threads=2,
    )
    ptrs = _make_device_ptrs(2, 1, 4, (0,))
    spec = FSLoadStoreSpec(_keys(2))
    try:
        if is_store:
            worker.submit_store(1, ptrs, spec)
        else:
            worker.submit_load(1, spec, ptrs)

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
        assert worker.get_finished() == []
    finally:
        release_first.set()
        worker.shutdown()


def _load(worker: ThreadPoolFSWorker, path) -> None:
    [completion] = worker.submit_io([(str(path), [_OP])], False, MagicMock())
    completion.result()


def test_ranks_write_the_file_of_the_tier_together(tmp_path, monkeypatch):
    """It has a slot for each rank, and must not appear before every rank wrote."""
    monkeypatch.setattr(torch, "Event", _DoneEvent)
    key = make_offload_key(b"chunk", 1)
    # Two engines store the chunk at the same time.
    store, other = FSLoadStoreSpec([key], "a"), FSLoadStoreSpec([key], "b")
    for spec, rank in [(store, 0), (other, 1), (other, 0)]:
        assert not list(tmp_path.glob("**/*.bin"))
        assert _store_as_rank(tmp_path, rank, spec)
    # A later store skips the chunk.
    files = sorted(tmp_path.glob("**/*"))
    assert _store_as_rank(tmp_path, 0, FSLoadStoreSpec([key], "c"))
    assert sorted(tmp_path.glob("**/*")) == files

    tier = TieringOffloadingSpec(
        make_offloading_config(worker_kv_bytes_per_block=4096, world_size=2)
    )
    mapper = FileMapper.from_offloading_spec(
        str(tmp_path), tier, tier.blocks_per_chunk, parallel_agnostic=True
    )
    path = mapper.get_file_name(key)
    assert [str(p) for p in tmp_path.glob("**/*.bin")] == [path]
    row = bytearray(tier.kv_bytes_per_chunk)
    assert os.path.getsize(path) == len(row)
    batch_load_block([path], memoryview(row), [0], len(row), use_o_direct=False)
    expected = bytearray(len(row))
    expected[:8] = b"\1" * 8
    expected[4096 : 4096 + 8] = b"\2" * 8
    assert row == expected


def test_rank_without_layers_of_a_group_stores_a_file(tmp_path, monkeypatch):
    """Pipeline stages can lack a group's layers, but the file needs their marks."""
    monkeypatch.setattr(torch, "Event", _DoneEvent)
    no_ptrs = np.empty(0, dtype=np.uint64)
    ptrs = DevicePointers(no_ptrs, no_ptrs, (1, 0), (0, 1), (0, 0))
    for rank in range(2):
        worker = _make_posix_worker(tmp_path, rank, world_size=2)
        spec = FSLoadStoreSpec([make_offload_key(b"chunk", 0)], "id")
        worker.submit_store(1, ptrs, spec)
        worker.wait({1})
        worker.shutdown()
    assert len(list(tmp_path.glob("**/*.bin"))) == 1


@pytest.mark.parametrize(
    "end", ["skip", "report", "reset", "shutdown", "reset+shutdown"]
)
def test_scheduler_removes_only_the_temp_file(tmp_path, monkeypatch, end):
    """No rank knows that another one failed, or that it skipped a chunk that another
    engine stored. So the scheduler cleans up."""
    key, ctx = make_offload_key(b"chunk", 1), ReqContext("r")
    trigger = StoreTrigger.ON_COMPUTE
    manager = _make_spec(tmp_path, 0, world_size=2).get_manager(None)
    output = manager.prepare_store([key], [16], ctx, trigger=trigger)
    if "reset" in end:
        manager.reset_cache([key], reset_id=1)

    monkeypatch.setattr(torch, "Event", _DoneEvent)
    assert _store_as_rank(tmp_path, 0, output.store_spec)
    success = end == "skip"
    if success:
        for rank in range(2):
            assert _store_as_rank(tmp_path, rank, FSLoadStoreSpec([key], "other"))
    else:
        monkeypatch.setattr(torch, "Event", _FailedEvent)
    assert _store_as_rank(tmp_path, 1, output.store_spec) is success

    if end == "reset":
        manager.on_reset_flushed(set(), reset_id=1)
    elif end in ("report", "skip"):
        transfer = CompletedTransfer([key], [16], ctx, trigger=trigger, success=success)
        manager.on_step_end(StepEndContext(transfers=[transfer]))
    for _ in range(2):  # shutdown() is idempotent
        manager.shutdown()
    left = [p.suffix for p in tmp_path.glob("**/*") if p.is_file()]
    assert left == ([".bin"] if success else [])


def test_reset_keeps_the_temp_files_of_another_reset(tmp_path, monkeypatch):
    """Ranks can still write them, the scheduler flushes each reset on its own."""
    monkeypatch.setattr(torch, "Event", _DoneEvent)
    ctx, trigger = ReqContext("r"), StoreTrigger.ON_COMPUTE
    manager = _make_spec(tmp_path, 0, world_size=2).get_manager(None)
    assert isinstance(manager, FSOffloadingManager)
    for reset_id in range(2):
        key = make_offload_key(b"chunk%d" % reset_id, 1)
        output = manager.prepare_store([key], [16], ctx, trigger=trigger)
        assert _store_as_rank(tmp_path, 0, output.store_spec)
        manager.reset_cache([key], reset_id=reset_id)
    manager.on_reset_flushed(set(), reset_id=0)
    manager._cleanup_pool.shutdown()
    assert len(list(tmp_path.glob("**/*.tmp"))) == 1
    manager.shutdown()
    assert not list(tmp_path.glob("**/*.tmp"))


@pytest.mark.parametrize("step", ["write_ops", "finish"])
def test_store_with_a_lost_temp_file_publishes_nothing(tmp_path, monkeypatch, step):
    """After a rank died, the others may still store while the scheduler cleans up."""
    monkeypatch.setattr(torch, "Event", _DoneEvent)
    spec = FSLoadStoreSpec([make_offload_key(b"chunk", 1)], "id")

    def remove_temp_file(*args):
        [path] = tmp_path.glob("**/*.tmp")
        path.unlink()
        return run_step(*args)

    assert _store_as_rank(tmp_path, 0, spec)
    owner = PosixFSWorker if step == "write_ops" else StoreFile
    run_step = getattr(owner, step)
    monkeypatch.setattr(owner, step, remove_temp_file)
    assert not _store_as_rank(tmp_path, 1, spec)
    assert not list(tmp_path.glob("**/*.bin"))


def test_two_ranks_can_find_all_marks(tmp_path, monkeypatch):
    """The slower one then finds no temp file to rename."""
    path = str(tmp_path / "block.bin")
    layouts = [FileLayout(num_ranks=2, rank_index=rank) for rank in range(2)]
    files = [StoreFile(path, "id", layout) for layout in layouts]
    assert all(file.begin() for file in files)
    # Both ranks mark before one of them reads, and read before one publishes.
    barrier, pread = threading.Barrier(2, timeout=10), os.pread
    read = lambda *args: (barrier.wait(), pread(*args), barrier.wait())[1]
    monkeypatch.setattr(os, "pread", read)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(StoreFile.finish, files))
    assert os.listdir(tmp_path) == ["block.bin"]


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
            1, FSLoadStoreSpec(_keys(1)), _make_device_ptrs(1, 1, 64, (0,))
        )
        worker.submit_load(
            2, FSLoadStoreSpec(_keys(1)), _make_device_ptrs(1, 1, 64, (0,))
        )
        job_ids = {1, 2}
    else:
        worker = _ScriptedFSWorker([[failed, pending]])
        worker.submit_load(
            1, FSLoadStoreSpec(_keys(2)), _make_device_ptrs(2, 1, 64, (0,))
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

    worker.submit_store(1, _make_device_ptrs(2, 1, 64, (0,)), FSLoadStoreSpec(_keys(2)))
    worker.submit_store(2, _make_device_ptrs(1, 1, 64, (0,)), FSLoadStoreSpec(_keys(1)))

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


class HostMemoryWorker(PosixFSWorker):
    """PosixFSWorker for KV caches in host memory."""

    def write_ops(self, file_path: str, ops: list[FileOp]) -> None:
        with open(os.open(file_path, os.O_CREAT | os.O_WRONLY), "wb") as f:
            # Direct I/O rewrites whole sectors, so other ranks' bytes in them get lost.
            for op in ops:
                start = round_down(op.file_offset, 4096)
                end = round_up(op.file_offset + op.size_bytes, 4096)
                os.pwrite(f.fileno(), bytes(end - start), start)
            for op in ops:
                data = ctypes.string_at(op.device_ptr, op.size_bytes)
                os.pwrite(f.fileno(), data, op.file_offset)

    def read_block(self, file_path: str, ops: list[FileOp]) -> None:
        with open(file_path, "rb") as f:
            for op in ops:
                data = os.pread(f.fileno(), op.size_bytes, op.file_offset)
                ctypes.memmove(op.device_ptr, data, op.size_bytes)


def _rank_shards(kv: torch.Tensor, tp_size: int) -> list[torch.Tensor]:
    """Each rank's KV heads of kv: (layers, blocks, tokens, heads, K and V)."""
    shards = kv.chunk(min(tp_size, kv.shape[3]), dim=3)
    return [
        shards[rank * len(shards) // tp_size].contiguous() for rank in range(tp_size)
    ]


def _canonical_config(
    tp_size: int, kv: torch.Tensor, root_dir, num_groups: int = 1
) -> OffloadingConfig:
    """Two blocks per file, and a layout that scatters a rank's part of a page."""
    num_layers, _, block_size, kv_heads, kv_dim = kv.shape
    config = make_gqa_offloading_spec(
        tp_size,
        layout="LBNHC",
        total_kv_heads=kv_heads,
        block_size=block_size,
        head_size=kv_dim // 2,
        blocks_per_chunk=2,
    ).config
    layers_per_group = num_layers // num_groups
    return replace(
        config,
        worker_kv_bytes_per_block=layers_per_group * config.worker_kv_bytes_per_block,
        extra_config={
            **config.extra_config,
            "root_dir": str(root_dir),
            "fs_backend": "HostMemoryWorker",
            "fs_backend_module_path": __name__,
        },
    )


def _canonical_worker(
    config: OffloadingConfig,
    rank: int,
    total_kv_heads: int,
    kv_cache: torch.Tensor,
    num_groups: int = 1,
) -> tuple[OffloadingWorker, DevicePointers]:
    """A rank's worker and pointers to all of its blocks, for each cache group."""
    config = replace(config, parallel=replace(config.parallel, rank=rank))
    _, num_blocks, block_size, num_kv_heads, kv_dim = kv_cache.shape
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=kv_dim // 2,
        dtype=kv_cache.dtype,
    )
    context = _RankContext(config.parallel.tp_size, 1, 1, 1, total_kv_heads, rank)
    page_size = spec.page_size_bytes
    refs, tensors = [], []
    for i, layer in enumerate(kv_cache):
        mapping = _layer_mapping(spec, layer.transpose(1, 2), num_blocks, context)
        refs.append(CanonicalKVCacheRef(i, page_size, mapping))
        pages = layer.flatten(1).view(torch.int8)
        tensors.append(CanonicalKVCacheTensor(pages, page_size))
    num_layers = len(refs) // num_groups
    groups = [refs[i : i + num_layers] for i in range(0, len(refs), num_layers)]
    kv_caches = CanonicalKVCaches(tensors, groups, packed=num_groups > 1)
    blocks = GPULoadStoreSpec(
        list(range(num_blocks)) * num_groups,
        [num_blocks] * num_groups,
        [0] * num_groups,
    )
    return (
        FSOffloadingSpec(config).get_worker(kv_caches),
        resolve_device_pointers(blocks, kv_caches),
    )


@pytest.mark.parametrize(
    "kv_heads, head_size, num_groups",
    [(2, 1024, 1), (1, 24, 1), (4, 1024, 2)],
    ids=["partly-replicated", "replicated", "packed-groups"],
)
@pytest.mark.parametrize("writer_tp, reader_tp", [(1, 4), (4, 1)])
def test_canonical_files_load_at_another_tp_size(
    monkeypatch, tmp_path, kv_heads, head_size, num_groups, writer_tp, reader_tp
):
    """A file is the KV of its blocks with all heads, whatever the TP size,
    padded to the CPU row. The ranks write each of its bytes once. Each group of a
    packed layout starts at byte 0 of its files."""
    monkeypatch.setattr(torch, "Event", _DoneEvent)
    seed = torch.Generator().manual_seed(0)
    kv = torch.randn(2, 8, 16, kv_heads, 2 * head_size, generator=seed).half()
    hashes = [bytes([i] * 32) for i in range(4 * num_groups)]
    keys = [make_offload_key(h, i // 4) for i, h in enumerate(hashes)]
    files = FSLoadStoreSpec(keys, "id")

    config = _canonical_config(writer_tp, kv, tmp_path, num_groups)
    stored_bytes = 0
    for rank, shard in enumerate(_rank_shards(kv, writer_tp)):
        worker, ptrs = _canonical_worker(config, rank, kv_heads, shard, num_groups)
        worker.submit_store(1, ptrs, files)
        worker.wait({1})
        [result] = worker.get_finished()
        assert result.transfer_size is not None
        stored_bytes += result.transfer_size
        worker.shutdown()
    assert stored_bytes == kv.nbytes

    config = _canonical_config(reader_tp, kv, tmp_path, num_groups)
    row_bytes = TieringOffloadingSpec(config).kv_bytes_per_chunk
    contents = [
        blocks.numpy().tobytes().ljust(row_bytes, b"\0")
        for group in kv.chunk(num_groups)
        for blocks in group.split(2, dim=1)
    ]
    assert {p.stem: p.read_bytes() for p in tmp_path.glob("**/*") if p.is_file()} == {
        h.hex(): content for h, content in zip(hashes, contents, strict=True)
    }

    for rank, shard in enumerate(_rank_shards(kv, reader_tp)):
        loaded = torch.zeros_like(shard, memory_format=torch.contiguous_format)
        worker, ptrs = _canonical_worker(config, rank, kv_heads, loaded, num_groups)
        worker.submit_load(1, files, ptrs)
        worker.wait({1})
        assert torch.equal(loaded, shard)
        worker.shutdown()


def test_rejects_canonical_pages_with_two_writers_in_a_sector(tmp_path):
    """Direct I/O rewrites whole sectors, so a rank could undo another's write."""
    kv = torch.zeros(1, 2, 16, 2, 64).half()
    config = _canonical_config(2, kv, tmp_path)
    with pytest.raises(ValueError, match="128 bytes at offset 128"):
        _canonical_worker(config, 1, 2, kv[:, :, :, 1:].contiguous())
