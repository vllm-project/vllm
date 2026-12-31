# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SharedOffloadRegion."""

import contextlib
import ctypes
import errno
import mmap
import os
import sys
import tempfile
import threading
import time
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
import torch

from tests.utils import core_dumped_bytes
from tests.v1.kv_offload.cpu.helpers import (
    PAGE_SIZE,
    _cleanup_file,
    _make_region,
    _region,
)
from vllm.utils.system_utils import get_mp_context
from vllm.v1.kv_offload.cpu import memory as memory_module
from vllm.v1.kv_offload.cpu import shared_offload_region as region_module
from vllm.v1.kv_offload.cpu.memory import (
    CPUOffloadMemoryBackend,
    CPUOffloadMemoryConfig,
)
from vllm.v1.kv_offload.cpu.platforms import cuda as cuda_module
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    SharedOffloadRegion,
    _wait_for_file_size,
)

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _set_spawn_method(monkeypatch):
    # On WSL, NVML is not compatible with fork so vLLM auto-overrides the
    # multiprocessing start method to 'spawn' with a warning. Set it explicitly
    # here so the override is a no-op and the warning is suppressed.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def _page_residency(mmap_obj: mmap.mmap, length: int) -> list[bool]:
    """Return Linux page-residency bits for a writable mmap."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        mincore = libc.mincore
    except AttributeError:
        pytest.skip("mincore is unavailable")

    page_count = (length + PAGE_SIZE - 1) // PAGE_SIZE
    mincore.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_ubyte),
    ]
    mincore.restype = ctypes.c_int
    vector = (ctypes.c_ubyte * page_count)()
    address = ctypes.addressof(ctypes.c_ubyte.from_buffer(mmap_obj))
    result = mincore(ctypes.c_void_p(address), length, vector)
    if result != 0:
        raise OSError(ctypes.get_errno())
    return [bool(value & 1) for value in vector]


@contextlib.contextmanager
def _multi_region(
    engine_id: str,
    num_workers: int,
    num_chunks: int = 4,
    cpu_page_size: int = PAGE_SIZE,
):
    """Context manager: create one SharedOffloadRegion per rank, clean up on exit."""
    regions = [
        SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=num_chunks,
            rank=rank,
            kv_bytes_per_chunk=num_workers * cpu_page_size,
            cpu_page_size=cpu_page_size,
            # These workers intentionally construct without a barrier.  The
            # owner must therefore be assigned by the last opener, not rank 0.
            unlink_owner=rank == num_workers - 1,
        )
        for rank in range(num_workers)
    ]
    try:
        yield regions
    finally:
        for r in regions:
            r.cleanup()


def _race_construct(
    engine_id: str,
    num_workers: int,
    num_chunks: int = 4,
    cpu_page_size: int = PAGE_SIZE,
) -> tuple[list[SharedOffloadRegion], list[Exception]]:
    """Spawn num_workers threads that all race to construct SharedOffloadRegion."""
    regions: list[SharedOffloadRegion | None] = [None] * num_workers
    errors: list[Exception] = []
    barrier = threading.Barrier(num_workers)

    def worker(rank: int) -> None:
        barrier.wait()  # all threads start at the same instant
        try:
            regions[rank] = SharedOffloadRegion(
                engine_id=engine_id,
                num_chunks=num_chunks,
                rank=rank,
                kv_bytes_per_chunk=num_workers * cpu_page_size,
                cpu_page_size=cpu_page_size,
                unlink_owner=False,
            )
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    return [r for r in regions if r is not None], errors


def _mp_race_construct_and_write(
    engine_id: str,
    num_chunks: int,
    rank: int,
    num_workers: int,
    cpu_page_size: int,
    fill_value: int,
    done_queue,
    cleanup_queue,
) -> None:
    """Race to construct a SharedOffloadRegion, write fill_value, then wait
    for the parent's cleanup signal before tearing down. The wait gives the
    parent a window to read the raw mmap before the unlink owner removes it."""
    try:
        region = SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=num_chunks,
            rank=rank,
            kv_bytes_per_chunk=num_workers * cpu_page_size,
            cpu_page_size=cpu_page_size,
            unlink_owner=False,
        )
        t = region.create_next_worker_view(cpu_page_size)
        t[:, :] = fill_value
        done_queue.put({"rank": rank, "error": None})
        cleanup_queue.get()  # wait for parent's verification to finish
        del t  # release view before cleanup to avoid BufferError
        region.cleanup()
    except Exception as e:
        done_queue.put({"rank": rank, "error": repr(e)})


def _mp_barrier_construct_and_hold(
    engine_id: str,
    rank: int,
    num_workers: int,
    barrier,
    fill_value: int,
    done_queue,
    replicated: bool = False,
) -> None:
    """Construct with a real cross-process barrier, write, then hold the
    mapping (no cleanup) until the parent SIGKILLs this process."""
    try:
        populate_calls = 0
        get_populate_write_fn = region_module._get_populate_write_fn

        def track_population(mmap_obj):
            nonlocal populate_calls
            populate_calls += 1
            return get_populate_write_fn(mmap_obj)

        region_module._get_populate_write_fn = track_population
        region = SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=2,
            rank=0 if replicated else rank,
            kv_bytes_per_chunk=PAGE_SIZE if replicated else num_workers * PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            barrier=lambda: barrier.wait(30),
            populate_shard=(rank, num_workers) if replicated else None,
            unlink_owner=rank == 0,
        )
        # The constructor's barrier precedes the unlink owner's unlink.
        barrier.wait(30)
        t = region.create_next_worker_view(PAGE_SIZE)
        if not replicated or rank == 0:
            t[:, :] = fill_value
        barrier.wait(30)
        # fd is only cleared by cleanup(), which this holder never calls.
        assert region.fd is not None
        done_queue.put(
            {
                "rank": rank,
                "error": None,
                "inode": os.fstat(region.fd).st_ino,
                "path_exists": os.path.exists(region.mmap_path),
                "populate_calls": populate_calls,
                "contents_match": bool((t == (1 if replicated else fill_value)).all()),
            }
        )
        time.sleep(60)  # hold the mapping until killed
    except Exception as e:
        done_queue.put({"rank": rank, "error": repr(e)})


def _mp_hisparse_allocate_and_hold(
    instance_id: str, tp_rank: int, local_world_size: int, barrier, done_queue
) -> None:
    """Allocate a shared HiSparse host pool as one TP rank, let each node's
    leader write it, then hold the mapping until the parent SIGKILLs us."""
    try:
        from vllm.v1.hisparse import runtime

        populated: list[tuple[int, int]] = []
        get_populate_write_fn = region_module._get_populate_write_fn

        def track_population(mmap_obj):
            populate = get_populate_write_fn(mmap_obj)

            def tracked(mm, offset, length):
                populated.append((offset, length))
                populate(mm, offset, length)

            return tracked

        region_module._get_populate_write_fn = track_population
        runtime.pin_tensor = lambda tensor: None
        runtime.check_hisparse_host_memory = lambda size: None
        tp_group = MagicMock(rank_in_group=tp_rank, world_size=4)
        tp_group.barrier.side_effect = lambda: barrier.wait(30)
        runtime.get_tp_group = lambda: tp_group
        runtime.get_tensor_model_parallel_rank = lambda: tp_rank
        config = SimpleNamespace(
            instance_id=instance_id,
            parallel_config=SimpleNamespace(
                data_parallel_index=0, local_world_size=local_world_size
            ),
        )
        _, region = runtime.allocate_hisparse_host_pools(
            config, [PAGE_SIZE], 4, PAGE_SIZE
        )
        pool = region.base_tensor
        leader = runtime.get_hisparse_host_leader_rank(config)
        if tp_rank == leader:
            pool.fill_(leader + 1)
        barrier.wait(30)
        done_queue.put(
            {
                "rank": tp_rank,
                "error": None,
                "leader": leader,
                "inode": os.fstat(region.fd).st_ino,
                "path_exists": os.path.exists(region.mmap_path),
                "populated": populated,
                "total_size": region.total_size_bytes,
                "contents_match": bool((pool == leader + 1).all()),
            }
        )
        time.sleep(60)  # hold the mapping until killed
    except Exception as e:
        done_queue.put({"rank": tp_rank, "error": repr(e)})


@pytest.fixture
def iid():
    """Fresh instance ID for each test."""
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# create_next_worker_view — shape, stride and storage offset
# ---------------------------------------------------------------------------


def test_create_next_worker_view_shape_and_stride(iid):
    """Returned tensor must have shape (num_chunks, tensor_page_size) and
    stride (row_stride, 1) where row_stride = cpu_page_size * num_workers."""
    with _region(iid, num_chunks=4, cpu_page_size=2 * PAGE_SIZE) as r:
        t = r.create_next_worker_view(PAGE_SIZE)
        assert t.shape == (4, PAGE_SIZE)
        # num_workers=1 → row_stride = cpu_page_size
        assert t.stride() == (2 * PAGE_SIZE, 1)
        del t


def test_create_next_worker_view_storage_offset_rank0(iid):
    """rank=0 worker's first tensor must start at byte 0 of the mmap."""
    with _region(iid, cpu_page_size=PAGE_SIZE, num_workers=2, rank=0) as r:
        t = r.create_next_worker_view(PAGE_SIZE)
        assert t.data_ptr() == r._base.data_ptr()  # storage_offset == 0
        del t


def test_create_next_worker_view_storage_offset_rank1(iid):
    """rank=1 worker's first tensor must start cpu_page_size bytes into the mmap."""
    with _multi_region(iid, num_workers=2, num_chunks=4) as (r0, r1):
        t1 = r1.create_next_worker_view(PAGE_SIZE)
        assert t1.data_ptr() == r1._base.data_ptr() + PAGE_SIZE
        del t1


def test_create_next_worker_view_row_stride_with_multiple_workers(iid):
    """With num_workers=4, row_stride must be 4 * cpu_page_size."""
    with _region(iid, num_chunks=2, num_workers=4) as r:
        t = r.create_next_worker_view(PAGE_SIZE)
        assert t.stride(0) == 4 * PAGE_SIZE
        del t


# ---------------------------------------------------------------------------
# create_next_worker_view — cursor advancement
# ---------------------------------------------------------------------------


def test_create_next_worker_view_cursor_advances(iid):
    """Each create_next_worker_view call must advance _worker_offset by
    tensor_page_size."""
    with _region(iid, cpu_page_size=3 * PAGE_SIZE) as r:
        assert r._worker_offset == 0
        r.create_next_worker_view(PAGE_SIZE)
        assert r._worker_offset == PAGE_SIZE
        r.create_next_worker_view(PAGE_SIZE)
        assert r._worker_offset == 2 * PAGE_SIZE
        r.create_next_worker_view(PAGE_SIZE)
        assert r._worker_offset == 3 * PAGE_SIZE  # exactly at area end


def test_create_next_worker_view_exact_fill_succeeds(iid):
    """Allocations whose total exactly equals cpu_page_size must all succeed."""
    with _region(iid, cpu_page_size=2 * PAGE_SIZE) as r:
        r.create_next_worker_view(PAGE_SIZE)  # first half
        r.create_next_worker_view(PAGE_SIZE)  # fills to area end — must not raise


# ---------------------------------------------------------------------------
# create_next_worker_view — overflow guard
# ---------------------------------------------------------------------------


def test_create_next_worker_view_single_overflow_raises(iid):
    """A single allocation larger than cpu_page_size must raise AssertionError."""
    with (
        _region(iid) as r,
        pytest.raises(AssertionError, match="exceeds worker area end"),
    ):
        r.create_next_worker_view(PAGE_SIZE + 1)


def test_create_next_worker_view_cumulative_overflow_raises(iid):
    """Successive allocations that cumulatively exceed cpu_page_size must raise."""
    with _region(iid, cpu_page_size=2 * PAGE_SIZE) as r:
        r.create_next_worker_view(PAGE_SIZE)  # ok — half used
        r.create_next_worker_view(PAGE_SIZE)  # ok — full
        with pytest.raises(AssertionError, match="exceeds worker area end"):
            r.create_next_worker_view(1)  # one byte too many


def test_create_next_worker_view_overflow_does_not_mutate_cursor(iid):
    """A failed create_next_worker_view must leave _worker_offset unchanged."""
    with _region(iid) as r:
        offset_before = r._worker_offset
        with pytest.raises(AssertionError):
            r.create_next_worker_view(PAGE_SIZE + 1)
        assert r._worker_offset == offset_before


# ---------------------------------------------------------------------------
# create_next_worker_view — data correctness and layout
# ---------------------------------------------------------------------------


def test_create_next_worker_view_write_visible_in_raw_mmap(iid):
    """Writes into a create_next_worker_view view must appear at the correct
    raw mmap offset"""
    with _region(iid, num_chunks=4) as r:
        t = r.create_next_worker_view(PAGE_SIZE)
        t[2, :] = 42  # write to chunk row 2

        raw = memoryview(r.mmap_obj)
        # num_workers=1 → row_stride = PAGE_SIZE; chunk 2 starts at byte 2*PAGE_SIZE
        chunk = bytes(raw[2 * PAGE_SIZE : 3 * PAGE_SIZE])
        assert all(b == 42 for b in chunk)
        del raw, t


def test_create_next_worker_view_multi_tensor_layout(iid):
    """Two tensors from the same worker land at consecutive byte offsets per row."""
    with _region(iid, num_chunks=2, cpu_page_size=2 * PAGE_SIZE) as r:
        ta = r.create_next_worker_view(PAGE_SIZE)
        tb = r.create_next_worker_view(PAGE_SIZE)

        ta[:, :] = 1
        tb[:, :] = 2

        raw = memoryview(r.mmap_obj)
        for chunk in range(2):
            row_offset = chunk * 2 * PAGE_SIZE  # num_workers=1
            assert all(b == 1 for b in raw[row_offset : row_offset + PAGE_SIZE])
            assert all(
                b == 2 for b in raw[row_offset + PAGE_SIZE : row_offset + 2 * PAGE_SIZE]
            )
        del raw, ta, tb


def test_create_next_worker_view_multiprocess_slots(iid):
    """Each worker process calls create_next_worker_view and writes distinct data;
    the parent verifies each slot lands at the correct interleaved offset."""
    num_workers = 2
    num_chunks = 4

    ctx = get_mp_context()
    done_queue = ctx.Queue()
    cleanup_queue = ctx.Queue()

    # Parent is rank 0; child is rank 1.
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=num_chunks,
        rank=0,
        kv_bytes_per_chunk=num_workers * PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        unlink_owner=False,
    )
    try:
        child = ctx.Process(
            target=_mp_race_construct_and_write,
            args=(
                iid,
                num_chunks,
                1,
                num_workers,
                PAGE_SIZE,
                22,
                done_queue,
                cleanup_queue,
            ),
        )
        child.start()

        t0 = region.create_next_worker_view(PAGE_SIZE)
        t0[:, :] = 11

        result = done_queue.get(timeout=30)
        assert result["error"] is None, result["error"]

        assert region.mmap_obj is not None
        raw = memoryview(region.mmap_obj)
        for chunk in range(num_chunks):
            row_start = chunk * num_workers * PAGE_SIZE
            w0 = bytes(raw[row_start : row_start + PAGE_SIZE])
            w1 = bytes(raw[row_start + PAGE_SIZE : row_start + 2 * PAGE_SIZE])
            assert all(b == 11 for b in w0), f"chunk {chunk}: rank0 slot wrong"
            assert all(b == 22 for b in w1), f"chunk {chunk}: rank1 slot wrong"

        del raw, t0  # release before finally triggers cleanup
        cleanup_queue.put(True)
        child.join(timeout=10)
        assert child.exitcode == 0
    finally:
        region.cleanup()
        _cleanup_file(region.mmap_path)


def test_create_next_worker_view_worker_isolation(iid):
    """Writes by worker 0 must not affect worker 1's slot and vice versa."""
    num_workers = 2
    num_chunks = 4
    with _multi_region(iid, num_workers=num_workers, num_chunks=num_chunks) as regions:
        t0 = regions[0].create_next_worker_view(PAGE_SIZE)
        t1 = regions[1].create_next_worker_view(PAGE_SIZE)

        t0[:, :] = 11
        t1[:, :] = 22

        raw = memoryview(regions[0].mmap_obj)
        for chunk in range(num_chunks):
            row_start = chunk * num_workers * PAGE_SIZE
            w0 = bytes(raw[row_start : row_start + PAGE_SIZE])
            w1 = bytes(raw[row_start + PAGE_SIZE : row_start + 2 * PAGE_SIZE])
            assert all(b == 11 for b in w0), f"chunk {chunk}: worker0 slot corrupted"
            assert all(b == 22 for b in w1), f"chunk {chunk}: worker1 slot corrupted"
        del raw, t0, t1  # release before finally triggers cleanup


# ---------------------------------------------------------------------------
# Constructor — initialization and joiner semantics
# ---------------------------------------------------------------------------


def test_file_exists_after_construction(iid):
    """The mmap file must be present on disk after __init__ completes."""
    with _region(iid, unlink_owner=False) as r:
        assert os.path.exists(r.mmap_path)


def test_file_has_correct_size(iid):
    """The mmap file size on disk must equal total_size_bytes."""
    with _region(iid, num_chunks=4, unlink_owner=False) as r:
        assert os.path.getsize(r.mmap_path) == 4 * PAGE_SIZE


# ---------------------------------------------------------------------------
# mmap_path
# ---------------------------------------------------------------------------


@pytest.fixture
def region_dir():
    """A fresh directory on /dev/shm, the filesystem regions live on."""
    with tempfile.TemporaryDirectory(prefix="vllm_offload_", dir="/dev/shm") as d:
        yield d


def test_mmap_path_places_every_segment_file(iid, region_dir, monkeypatch):
    """With mmap_path, every segment file is created there and nothing at the
    per-engine path, and cleanup removes them all."""
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    path = os.path.join(region_dir, "region.mmap")
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=3,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        num_segments=3,
        mmap_path=path,
        unlink_owner=False,
    )
    segments = region._segments
    try:
        assert [p for p, _, _ in segments] == [path, f"{path}.1", f"{path}.2"]
        assert all(os.path.exists(p) for p, _, _ in segments)
        assert not os.path.exists(f"/dev/shm/vllm_offload_{iid}.mmap")
    finally:
        region._unlink()
        region.cleanup()
    assert not any(os.path.exists(p) for p, _, _ in segments)


@pytest.mark.parametrize(
    "custom_path", [False, True], ids=["engine-path", "custom-path"]
)
def test_restart_with_orphaned_segment(iid, tmp_path, monkeypatch, custom_path):
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    monkeypatch.setattr(region_module, "SHM_PATH", str(tmp_path))
    monkeypatch.setattr(memory_module, "SHM_PATH", str(tmp_path))
    path = str(tmp_path / "caller.mmap") if custom_path else None
    with _region(iid, mmap_path=path, num_segments=2, unlink_owner=False) as old:
        old.mmap_obj[-1] = 42
        os.unlink(old.mmap_path)  # Interrupted cleanup left the suffix linked.
        if custom_path:
            with pytest.raises(FileExistsError):
                _make_region(iid, mmap_path=path, num_segments=2)
            assert (tmp_path / "caller.mmap.1").read_bytes()[-1] == 42
        else:
            with _region(iid, num_segments=2) as fresh:
                assert fresh.mmap_obj[-1] == 0
                fresh.mmap_obj[-1] = 7
            assert old.mmap_obj[-1] == 42


@pytest.mark.parametrize("relative", [False, True])
def test_mmap_path_checks_free_space_where_the_region_lives(
    iid, region_dir, monkeypatch, relative
):
    """The creator checks free space in mmap_path's directory, not /dev/shm;
    a relative path resolves against the working directory."""
    check = MagicMock()
    monkeypatch.setattr(region_module, "check_shm_free_space", check)
    monkeypatch.chdir(region_dir)
    path = "region.mmap" if relative else os.path.join(region_dir, "region.mmap")
    with _region(iid, mmap_path=path):
        assert os.path.exists(os.path.join(region_dir, "region.mmap"))
    check.assert_called_once_with(
        4 * PAGE_SIZE,
        shm_path=region_dir,
        allocation_name=f"CPU KV offload shared region in {region_dir}",
    )


def test_madvise_success_selects_madvise_population(iid, monkeypatch):
    """A successful probe must keep using MADV_POPULATE_WRITE — the fallback
    helper must never be invoked on a kernel that accepts the advice.

    Spies on both helpers so we can verify call counts: 1 probe call +
    N populate calls, fallback 0 times.
    """
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    madvise_calls: list[tuple[int, int, int]] = []
    fallback_calls: list[tuple[int, int]] = []

    def _spy_madvise(mm, off, ln):
        madvise_calls.append((off, ln, id(mm)))

    def _spy_fallback(mm, off, ln):
        fallback_calls.append((off, ln))

    monkeypatch.setattr(sor, "_madvise_populate_write", _spy_madvise)
    monkeypatch.setattr(sor, "_fallback_populate_write", _spy_fallback)

    num_chunks = 3
    num_workers = 2
    with _region(iid, num_chunks=num_chunks, num_workers=num_workers, rank=1):
        # 1 probe (PAGESIZE) + N populate calls (one per chunk per worker column).
        expected_populate = num_chunks  # ranked path: one call per chunk
        mmap_id = madvise_calls[0][2]
        assert madvise_calls == [
            (0, mmap.PAGESIZE, mmap_id),
            (mmap.PAGESIZE, mmap.PAGESIZE, mmap_id),
            (3 * mmap.PAGESIZE, mmap.PAGESIZE, mmap_id),
            (5 * mmap.PAGESIZE, mmap.PAGESIZE, mmap_id),
        ]
        assert len(madvise_calls) == 1 + expected_populate
        assert fallback_calls == [], (
            "native-path constructor must not invoke the fallback helper"
        )


@pytest.mark.parametrize(
    "shard, expected",
    [((1, 2), [(3 * PAGE_SIZE, 3 * PAGE_SIZE)]), ((3, 4), [])],
)
def test_populate_shard_prefaults_only_its_share(iid, monkeypatch, shard, expected):
    """Workers that map the same bytes each pre-fault one contiguous share
    (page-rounded; a trailing share may be empty) instead of the whole region."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    madvise_calls: list[tuple[int, int]] = []

    def populate(mm, off, ln):
        assert not os.path.exists(f"/dev/shm/vllm_offload_{iid}.mmap")
        madvise_calls.append((off, ln))

    monkeypatch.setattr(sor, "_madvise_populate_write", populate)

    def check_population():
        if barrier.call_count == 2:
            assert madvise_calls == [(0, PAGE_SIZE), *expected]

    barrier = MagicMock(side_effect=check_population)
    with _region(
        iid, num_chunks=3, num_workers=2, populate_shard=shard, barrier=barrier
    ):
        assert madvise_calls == [(0, PAGE_SIZE), *expected]
        assert barrier.call_count == 2


def test_deferred_prefault_fills_worker_slots(iid):
    with _region(iid, num_chunks=3, num_workers=2, rank=1, populate=False) as r:
        assert not any(_page_residency(r.mmap_obj, r.total_size_bytes))
        for offset, length in r.prefault_ranges():
            r.prefault(offset, length)
        resident = _page_residency(r.mmap_obj, r.total_size_bytes)
        for offset, length in r.iter_worker_slot_ranges():
            first, last = offset // r.page_size, (offset + length - 1) // r.page_size
            assert all(resident[first : last + 1])


def test_deferred_prefault_shard_covers_region_from_its_share(iid):
    """Workers that share every byte pin all of it, so each pre-faults all of
    it, starting at its own share."""
    with _region(iid, num_chunks=3, num_workers=2, populate=False) as r:
        ranges = r.prefault_ranges((1, 2))
        assert ranges == [(3 * PAGE_SIZE, 3 * PAGE_SIZE), (0, 3 * PAGE_SIZE)]
        for offset, length in ranges:
            r.prefault(offset, length)
        assert all(_page_residency(r.mmap_obj, r.total_size_bytes))


def test_madvise_einval_selects_fallback_for_ranked_region(iid, monkeypatch):
    """An EINVAL probe must select fallback for every ranked chunk."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    fallback_calls: list[tuple[int, int]] = []
    real_fallback = sor._fallback_populate_write

    def _raise_einval(mm, off, ln):
        raise OSError(errno.EINVAL, "simulated unsupported kernel")

    def _spy_fallback(mm, off, ln):
        fallback_calls.append((off, ln))
        return real_fallback(mm, off, ln)

    monkeypatch.setattr(sor, "_madvise_populate_write", _raise_einval)
    monkeypatch.setattr(sor, "_fallback_populate_write", _spy_fallback)

    with _region(iid, num_chunks=3, num_workers=2, rank=1):
        assert fallback_calls == [
            (mmap.PAGESIZE, mmap.PAGESIZE),
            (3 * mmap.PAGESIZE, mmap.PAGESIZE),
            (5 * mmap.PAGESIZE, mmap.PAGESIZE),
        ]


def test_madvise_einval_selects_fallback_for_unranked_region(iid, monkeypatch):
    """An EINVAL probe must select fallback for the whole unranked region."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    fallback_calls: list[tuple[int, int]] = []
    real_fallback = sor._fallback_populate_write

    def _raise_einval(mm, off, ln):
        raise OSError(errno.EINVAL, "simulated unsupported kernel")

    def _spy_fallback(mm, off, ln):
        fallback_calls.append((off, ln))
        return real_fallback(mm, off, ln)

    monkeypatch.setattr(sor, "_madvise_populate_write", _raise_einval)
    monkeypatch.setattr(sor, "_fallback_populate_write", _spy_fallback)

    with _region(iid, num_chunks=3, num_workers=2, rank=None):
        assert fallback_calls == [(0, 6 * mmap.PAGESIZE)]


def test_fallback_populate_write_preserves_bytes_and_faults_pages():
    """Fallback preserves existing bytes and touches every target page."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    size = 3 * mmap.PAGESIZE
    if not hasattr(mmap, "MADV_DONTNEED"):
        pytest.skip("MADV_DONTNEED is unavailable")

    mmap_obj = mmap.mmap(
        -1,
        size,
        flags=mmap.MAP_SHARED,
        prot=mmap.PROT_READ | mmap.PROT_WRITE,
    )
    try:
        mmap_obj.madvise(mmap.MADV_DONTNEED, 0, size)
        if any(_page_residency(mmap_obj, size)):
            pytest.skip("kernel did not discard anonymous mmap pages")

        mmap_obj[0] = 0xAB
        assert _page_residency(mmap_obj, size) == [True, False, False]

        sor._fallback_populate_write(mmap_obj, 0, size)

        assert _page_residency(mmap_obj, size) == [True, True, True]
        assert mmap_obj[0] == 0xAB
    finally:
        mmap_obj.close()


def test_madvise_unexpected_oserror_propagates(iid, monkeypatch):
    """Only EINVAL triggers the fallback.  Other OSErrors (e.g. EIO) must
    propagate out of __init__, not be silently masked by the fallback branch.
    """
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    monkeypatch.setattr(
        sor,
        "_madvise_populate_write",
        lambda mm, off, ln: (_ for _ in ()).throw(
            OSError(errno.EIO, "simulated I/O failure")
        ),
    )
    with pytest.raises(OSError) as exc_info:
        _make_region(iid)
    assert exc_info.value.errno == errno.EIO


def test_madvise_efault_raises_shm_diagnostic():
    """EFAULT from MADV_POPULATE_WRITE (a full tmpfs) becomes an OSError naming
    /dev/shm, chained to the original error; EINVAL passes through."""
    from vllm.v1.kv_offload.cpu import shared_offload_region as sor

    efault = OSError(errno.EFAULT, "Bad address")
    with pytest.raises(OSError, match="/dev/shm") as exc_info:
        sor._madvise_populate_write(
            SimpleNamespace(madvise=MagicMock(side_effect=efault)), 0, PAGE_SIZE
        )
    assert exc_info.value.errno == errno.EFAULT
    assert exc_info.value.__cause__ is efault

    einval = OSError(errno.EINVAL, "Invalid argument")
    with pytest.raises(OSError) as einval_info:
        sor._madvise_populate_write(
            SimpleNamespace(madvise=MagicMock(side_effect=einval)), 0, PAGE_SIZE
        )
    assert einval_info.value is einval


def test_segmented_region_maps_files_back_to_back(iid, monkeypatch):
    """Rows split over three shm files mapped back to back: each worker sees
    the other's writes in every file, and the creator removes every file."""
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    # The reservation must not need a writable temp directory.
    monkeypatch.setattr(tempfile, "tempdir", "/nonexistent")
    map_segments = SharedOffloadRegion._map_segments

    def check_reservation(region):
        base = ctypes.addressof(ctypes.c_char.from_buffer(region.mmap_obj))
        in_reservation = False
        with open("/proc/self/smaps") as smaps:
            for line in smaps:
                fields = line.split()
                if "-" in fields[0]:
                    start, end = (int(value, 16) for value in fields[0].split("-"))
                    in_reservation = start <= base < end
                elif in_reservation and fields[0] == "VmFlags:":
                    assert "ac" not in fields[1:]
                    break
            else:
                pytest.fail("Reservation mapping was absent from smaps")
        map_segments(region)

    monkeypatch.setattr(SharedOffloadRegion, "_map_segments", check_reservation)
    regions = [
        SharedOffloadRegion(
            engine_id=iid,
            num_chunks=5,
            rank=rank,
            kv_bytes_per_chunk=2 * PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            num_segments=3,
            unlink_owner=rank == 1,
        )
        for rank in range(2)
    ]
    segments = regions[0]._segments
    try:
        assert [length // PAGE_SIZE for _, _, length in segments] == [4, 4, 2]
        for rank, region in enumerate(regions):
            ranges = list(region.iter_worker_slot_ranges())
            first_row = rank * 5 // 2
            assert ranges[0] == ((first_row * 2 + rank) * PAGE_SIZE, PAGE_SIZE)
            assert sorted(ranges) == [
                ((row * 2 + rank) * PAGE_SIZE, PAGE_SIZE) for row in range(5)
            ]
            region.create_next_worker_view(PAGE_SIZE).fill_(rank + 1)
        rows = regions[0].base_tensor.view(5, 2, PAGE_SIZE)
        assert (rows[:, 0] == 1).all() and (rows[:, 1] == 2).all()
        del rows
    finally:
        for region in regions:
            region.cleanup()
    assert not any(os.path.exists(path) for path, _, _ in segments)


def test_segment_creation_failure_removes_partial_segments(iid, monkeypatch):
    """A failed segment truncate must close its fd and remove every pathname."""
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    real_ftruncate = os.ftruncate
    real_open = os.open
    opened_fds: list[int] = []

    def track_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened_fds.append(fd)
        return fd

    def fail_first_ftruncate(fd, length):
        if len(opened_fds) == 2 and fd == opened_fds[1]:
            raise OSError(errno.EFBIG, "simulated segment size failure")
        return real_ftruncate(fd, length)

    monkeypatch.setattr(region_module.os, "open", track_open)
    monkeypatch.setattr(region_module.os, "ftruncate", fail_first_ftruncate)

    with pytest.raises(OSError, match="simulated segment size failure"):
        SharedOffloadRegion(
            engine_id=iid,
            num_chunks=2,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            num_segments=2,
            unlink_owner=True,
        )

    assert len(opened_fds) == 2
    for fd in opened_fds:
        with pytest.raises(OSError):
            os.fstat(fd)
    assert not any(
        os.path.exists(path)
        for path in (
            f"/dev/shm/vllm_offload_{iid}.mmap",
            f"/dev/shm/vllm_offload_{iid}.mmap.1",
        )
    )


@pytest.mark.parametrize("num_segments", [1, 3])
def test_region_is_left_out_of_core_dumps(iid, monkeypatch, num_segments):
    """Every mapping of the region, segment files included, is skipped by
    core dumps."""
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=5,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        num_segments=num_segments,
        unlink_owner=True,
    )
    try:
        assert len(region._segments) == num_segments
        start = region.base_tensor.data_ptr()
        assert core_dumped_bytes(start, start + region.total_size_bytes) == 0
    finally:
        region.cleanup()


@pytest.mark.parametrize("num_segments", [1, 3])
def test_single_chunk_segments_preserve_shared_canonical_views(
    iid, monkeypatch, num_segments
):
    """Backing boundaries must not change flat HiSparse views or peer writes."""
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    huge_page = 2 << 20
    pool_bytes = 5 * huge_page + PAGE_SIZE
    regions = [
        SharedOffloadRegion(
            engine_id=iid,
            num_chunks=1,
            rank=0,
            kv_bytes_per_chunk=pool_bytes,
            cpu_page_size=pool_bytes,
            num_segments=num_segments,
            unlink_owner=rank == 1,
        )
        for rank in range(2)
    ]
    paths = [path for path, _, _ in regions[0]._segments]
    try:
        assert len(paths) == num_segments
        segments = regions[0]._segments
        assert all(offset % huge_page == 0 for _, offset, _ in segments)
        assert sum(length for _, _, length in segments) == pool_bytes
        if num_segments > 1:
            assert [length for _, _, length in segments] == [
                2 * huge_page,
                2 * huge_page,
                huge_page + PAGE_SIZE,
            ]
        a = regions[0].create_canonical_view(0, pool_bytes)
        b = regions[1].create_canonical_view(0, pool_bytes)
        a.fill_(17)
        assert (b == 17).all()
        b[2 * huge_page - 1 : 2 * huge_page + 1] = 29
        assert (a[2 * huge_page - 1 : 2 * huge_page + 1] == 29).all()
        del a, b
    finally:
        for region in regions:
            region.cleanup()
    assert not any(os.path.exists(path) for path in paths)


# ---------------------------------------------------------------------------
# Multi-worker race — concurrent construction
# ---------------------------------------------------------------------------


def test_multi_worker_race_shared_memory_visible(iid):
    """After a concurrent construction race, MAP_SHARED is intact across all workers."""
    num_workers = 8
    regions, errors = _race_construct(iid, num_workers=num_workers)
    try:
        assert not errors, f"Workers raised: {errors}"
        assert len(regions) == num_workers, "Some workers failed to construct"

        writer_mmap = regions[0].mmap_obj
        assert writer_mmap is not None
        writer_mmap[0] = 0xAB
        for r in regions:
            assert r.total_size_bytes == 4 * num_workers * PAGE_SIZE
            assert r.mmap_obj is not None
            assert r.mmap_obj[0] == 0xAB
    finally:
        for r in regions:
            r.cleanup()
        if regions:
            _cleanup_file(regions[0].mmap_path)


def test_multiprocess_race_construct_and_write(iid):
    """N processes race to construct the same SharedOffloadRegion, each writes
    fill_value = rank+1 into their slot; parent verifies interleaved layout."""
    num_workers = 4
    num_chunks = 3

    ctx = get_mp_context()
    done_queue = ctx.Queue()
    cleanup_queue = ctx.Queue()

    procs = [
        ctx.Process(
            target=_mp_race_construct_and_write,
            args=(
                iid,
                num_chunks,
                rank,
                num_workers,
                PAGE_SIZE,
                rank + 1,
                done_queue,
                cleanup_queue,
            ),
        )
        for rank in range(num_workers)
    ]
    for p in procs:
        p.start()

    results = {}
    for _ in range(num_workers):
        r = done_queue.get(timeout=30)
        results[r["rank"]] = r

    for rank, r in results.items():
        assert r["error"] is None, f"rank {rank}: {r['error']}"

    # Read the raw file while all workers still hold it open.
    mmap_path = f"/dev/shm/vllm_offload_{iid}.mmap"
    with open(mmap_path, "rb") as f:
        raw = f.read()

    for chunk in range(num_chunks):
        for w in range(num_workers):
            slot_start = (chunk * num_workers + w) * PAGE_SIZE
            slot = raw[slot_start : slot_start + PAGE_SIZE]
            expected = w + 1  # fill_value = rank + 1
            assert all(b == expected for b in slot), (
                f"chunk {chunk}, worker {w}: expected {expected} but got wrong bytes"
            )

    # Unblock all workers to clean up.
    for _ in range(num_workers):
        cleanup_queue.put(True)
    for p in procs:
        p.join(timeout=10)
        assert p.exitcode == 0
    _cleanup_file(mmap_path)


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------


def test_cleanup_creator_all_effects(iid):
    """cleanup() on the creator closes mmap, closes fd, and removes the file."""
    r = _make_region(iid, unlink_owner=False)
    path = r.mmap_path
    assert os.path.exists(path)
    # captured before cleanup(), which clears both attributes on the region
    fd = r.fd
    mmap_obj = r.mmap_obj
    assert fd is not None
    assert mmap_obj is not None

    r.cleanup()

    assert mmap_obj.closed, "mmap should be closed after cleanup"
    assert not os.path.exists(path), "creator should remove the file"
    with pytest.raises(OSError):
        os.fstat(fd)  # fd should be closed


def test_cleanup_non_creator_all_effects(iid):
    """cleanup() on a non-creator closes mmap and fd, but leaves the file on disk."""
    r0 = _make_region(iid, unlink_owner=False)  # initializer
    r1 = _make_region(iid, unlink_owner=False)  # joiner
    path = r0.mmap_path
    # captured before cleanup(), which clears both attributes on the region
    fd1 = r1.fd
    mmap_obj1 = r1.mmap_obj
    assert fd1 is not None
    assert mmap_obj1 is not None
    try:
        r1.cleanup()

        assert mmap_obj1.closed, "mmap should be closed after cleanup"
        assert os.path.exists(path), "non-owner must not remove the file"
        with pytest.raises(OSError):
            os.fstat(fd1)  # fd should be closed
    finally:
        r0.cleanup()
        _cleanup_file(path)


def test_no_barrier_unlink_owner_failure_removes_joined_path(iid, monkeypatch):
    """A failed non-owner preserves the caller's file for the terminal owner."""
    initializer = _make_region(iid, unlink_owner=False)
    path = initializer.mmap_path
    monkeypatch.setattr(
        region_module.mmap,
        "mmap",
        MagicMock(side_effect=OSError("scheduler mmap failed")),
    )
    try:
        with pytest.raises(OSError, match="scheduler mmap failed"):
            _make_region(iid, rank=None, mmap_path=path, unlink_owner=False)
        assert os.path.exists(path)

        with pytest.raises(OSError, match="scheduler mmap failed"):
            _make_region(iid, rank=None, unlink_owner=True)

        assert not os.path.exists(path)
    finally:
        initializer.cleanup()
        _cleanup_file(path)


def test_cleanup_unregisters_every_pinned_chunk(iid):
    """cleanup() must release every chunk from a split host registration."""
    r = _make_region(iid)
    registrar = MagicMock(spec=DeviceRuntime)
    r._registrar = registrar
    r.pinned_addresses = [0x100000, 0x200000, 0x300000]
    r.is_pinned = True

    r.cleanup()

    assert registrar.unregister_host.call_args_list == [
        call(0x300000),
        call(0x200000),
        call(0x100000),
    ]


def test_host_registration_reuses_cudart(monkeypatch):
    """Registering and releasing multiple slots constructs one runtime wrapper."""
    cudart = MagicMock()
    cudart.cudaHostRegister.return_value = 0
    cudart.cudaHostUnregister.return_value = 0
    constructor = MagicMock(return_value=cudart)
    monkeypatch.setattr(cuda_module, "CudaRTLibrary", constructor)
    cuda_module._get_cudart.cache_clear()
    try:
        runtime = cuda_module.CudaRuntime()
        for ptr in (0x100000, 0x200000):
            assert runtime.register_host(ptr, PAGE_SIZE)
            runtime.unregister_host(ptr)
        constructor.assert_called_once_with()
        assert cudart.cudaHostRegister.call_count == 2
        assert cudart.cudaHostUnregister.call_count == 2
    finally:
        cuda_module._get_cudart.cache_clear()


def test_cleanup_after_create_next_worker_view_releases_mmap(iid):
    """cleanup() must close the mmap even after create_next_worker_view was called.
    create_next_worker_view returns a view that shares storage with _base; both must be
    released before mmap.close() can succeed."""
    r = _make_region(iid)
    mmap_obj = r.mmap_obj  # captured before cleanup() clears it
    assert mmap_obj is not None

    t = r.create_next_worker_view(PAGE_SIZE)
    del t

    r.cleanup()

    assert mmap_obj.closed, "mmap should be closed after releasing the tensor"


# ---------------------------------------------------------------------------
# _wait_for_file_size
# ---------------------------------------------------------------------------


def test_wait_for_file_size_already_large_enough(tmp_path):
    """_wait_for_file_size must return immediately when file is already big enough."""
    fd = os.open(str(tmp_path / "ready.mmap"), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.ftruncate(fd, PAGE_SIZE)
        start = time.monotonic()
        _wait_for_file_size(fd, PAGE_SIZE, timeout=5.0)
        assert time.monotonic() - start < 0.5
    finally:
        os.close(fd)


def test_wait_for_file_size_waits_for_grow(tmp_path):
    """_wait_for_file_size must return once a background thread grows the file."""
    fd = os.open(str(tmp_path / "grow.mmap"), os.O_CREAT | os.O_RDWR, 0o600)
    try:

        def grow():
            time.sleep(0.05)
            os.ftruncate(fd, PAGE_SIZE)

        t = threading.Thread(target=grow)
        t.start()
        _wait_for_file_size(fd, PAGE_SIZE, timeout=5.0)  # must not raise
        t.join()
    finally:
        os.close(fd)


def test_wait_for_file_size_timeout(tmp_path):
    """_wait_for_file_size must raise TimeoutError when the file never grows."""
    fd = os.open(str(tmp_path / "stuck.mmap"), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        with pytest.raises(TimeoutError):
            _wait_for_file_size(fd, PAGE_SIZE, timeout=0.1)
    finally:
        os.close(fd)


@pytest.mark.skip_global_cleanup
def test_wait_for_file_size_rejects_unlinked_file(tmp_path):
    path = tmp_path / "unlinked.mmap"
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.unlink(path)
        with pytest.raises(RuntimeError, match="creator failed"):
            _wait_for_file_size(fd, PAGE_SIZE, timeout=1.0)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Constructor — capacity validation
# ---------------------------------------------------------------------------


@pytest.mark.skip_global_cleanup
@pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="requires /dev/shm")
def test_creator_memory_check_runs_only_for_creator(iid):
    checked_sizes: list[int] = []
    creator = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=4,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        creator_memory_check=checked_sizes.append,
        unlink_owner=False,
    )
    joiner: SharedOffloadRegion | None = None
    try:
        joiner = SharedOffloadRegion(
            engine_id=iid,
            num_chunks=4,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            creator_memory_check=checked_sizes.append,
            unlink_owner=False,
        )
        assert checked_sizes == [4 * PAGE_SIZE]
    finally:
        if joiner is not None:
            joiner.cleanup()
        creator.cleanup()
        _cleanup_file(creator.mmap_path)


def test_insufficient_space_raises_clear_error(monkeypatch):
    """A failed creator capacity check must clean up and give a clear error."""
    import vllm.v1.kv_offload.cpu.shared_offload_region as region

    engine_id = str(uuid.uuid4())
    mmap_path = f"/dev/shm/vllm_offload_{engine_id}.mmap"
    # A real fd and a real file keep os.fstat/os.stat unpatched: patching those
    # process-wide breaks unrelated machinery that runs during the test.
    fd = os.open(mmap_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    mock_open = MagicMock(return_value=fd)
    mock_unlink = MagicMock()
    mock_close = MagicMock()
    monkeypatch.setattr(region.os, "open", mock_open)
    monkeypatch.setattr(region.os, "unlink", mock_unlink)
    monkeypatch.setattr(region.os, "close", mock_close)
    mock_check = MagicMock(
        side_effect=RuntimeError("Insufficient space in /dev/shm: 30 GB required.")
    )
    monkeypatch.setattr(
        region,
        "check_shm_free_space",
        mock_check,
    )

    with pytest.raises(RuntimeError, match="Insufficient space"):
        SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=4,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            unlink_owner=True,
        )

    try:
        mock_unlink.assert_called_once_with(mmap_path)
        mock_close.assert_called_once_with(fd)
        mock_check.assert_called_once_with(
            4 * PAGE_SIZE,
            shm_path="/dev/shm",
            allocation_name="CPU KV offload shared region in /dev/shm",
        )
    finally:
        # os.* are still patched on the real module; restore before real cleanup.
        monkeypatch.undo()
        os.close(fd)
        _cleanup_file(mmap_path)


def test_ftruncate_failure_removes_newly_created_file(monkeypatch):
    """A failed initialization must close and unlink its newly created file."""
    import vllm.v1.kv_offload.cpu.shared_offload_region as region

    engine_id = str(uuid.uuid4())
    mmap_path = f"/dev/shm/vllm_offload_{engine_id}.mmap"
    mock_unlink = MagicMock()
    mock_close = MagicMock()
    fd = os.open(mmap_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    monkeypatch.setattr(region.os, "open", MagicMock(return_value=fd))
    monkeypatch.setattr(region.os, "unlink", mock_unlink)
    monkeypatch.setattr(region.os, "close", mock_close)
    monkeypatch.setattr(region, "check_shm_free_space", MagicMock())
    monkeypatch.setattr(
        region.os,
        "ftruncate",
        MagicMock(side_effect=OSError("ftruncate failed")),
    )

    with pytest.raises(OSError, match="ftruncate failed"):
        SharedOffloadRegion(
            engine_id=engine_id,
            num_chunks=4,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            unlink_owner=True,
        )

    try:
        mock_unlink.assert_called_once_with(mmap_path)
        mock_close.assert_called_once_with(fd)
    finally:
        # os.* are still patched on the real module; restore before real cleanup.
        monkeypatch.undo()
        os.close(fd)
        _cleanup_file(mmap_path)


# ---------------------------------------------------------------------------
# Unlink-after-barrier — leak immunity to hard kills
# ---------------------------------------------------------------------------


def test_cleanup_keeps_region_mapped_while_buffers_are_exported(iid):
    """A native user's buffer export must block unmapping -- unmapping under it
    would let the NIC write into reused address space. The pathname still goes."""
    region = _make_region(iid)
    export = ctypes.c_char.from_buffer(region.mmap_obj)
    try:
        region.cleanup()
        assert region.mmap_obj is not None and not region.mmap_obj.closed
        assert not os.path.exists(region.mmap_path), "pathname must still go"
        assert region.mmap_obj[0:1] == b"\x00", "mapping must stay readable"
    finally:
        del export
        region.mmap_obj.close()  # type: ignore[union-attr]
        _cleanup_file(region.mmap_path)


def test_cleanup_keeps_kv_memoryview_valid(iid):
    """A borrowed KV memoryview remains usable after region cleanup."""
    region = _make_region(iid)
    view = region.create_kv_memoryview()
    try:
        view[0, 0] = 17
        region.cleanup()

        assert region.mmap_obj is not None and not region.mmap_obj.closed
        assert view[0, 0] == 17
        view[0, 0] = 29
        assert region.mmap_obj[0:1] == b"\x1d"
    finally:
        view.release()
        if region.mmap_obj is not None and not region.mmap_obj.closed:
            region.mmap_obj.close()
        _cleanup_file(region.mmap_path)


def test_private_region_unlinked_once_mapped(iid):
    """A private region has no joiners, so its name is dropped without a
    barrier while the mapping stays valid."""
    path = f"/dev/shm/vllm_offload_{iid}.mmap"

    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=4,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        unlink_owner=True,
        private=True,
    )
    try:
        assert not os.path.exists(path)
        t = region.create_next_worker_view(PAGE_SIZE)
        t[:, :] = 7
        assert region.mmap_obj is not None
        assert memoryview(region.mmap_obj)[0] == 7
        del t
    finally:
        region.cleanup()
        _cleanup_file(path)


def test_backing_file_unlinked_after_barrier(iid):
    """The file must exist until the barrier releases (late joiners need the
    name) and be gone right after, so no exit path can leak it."""
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    seen_at_barrier = []

    region = _make_region(
        iid, barrier=lambda: seen_at_barrier.append(os.path.exists(path))
    )
    try:
        assert seen_at_barrier == [True], "file must exist during rendezvous"
        assert not os.path.exists(path), "name must be dropped after the barrier"
        t = region.create_next_worker_view(PAGE_SIZE)
        t[:, :] = 7
        assert region.mmap_obj is not None
        assert memoryview(region.mmap_obj)[0] == 7, "mapping must stay valid"
        del t
        # A stale generation must not unlink the path of its replacement.
        replacement = _make_region(iid, unlink_owner=False)
        try:
            region._unlink()
            assert os.stat(path).st_ino == os.fstat(replacement.fd).st_ino
        finally:
            replacement.cleanup()
    finally:
        region.cleanup()
        _cleanup_file(path)


def test_base_tensor_failure_after_barrier_aborts_region(iid, monkeypatch):
    """Post-barrier setup errors must release the mapping and shared path."""
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    real_mmap = mmap.mmap
    mapped_fds: list[int] = []
    mapped_objects: list[mmap.mmap] = []

    def record_mmap(fd, *args, **kwargs):
        mapped_fds.append(fd)
        mapped_obj = real_mmap(fd, *args, **kwargs)
        mapped_objects.append(mapped_obj)
        return mapped_obj

    def fail_frombuffer(*args, **kwargs):
        raise RuntimeError("base tensor failed")

    monkeypatch.setattr(region_module.mmap, "mmap", record_mmap)
    monkeypatch.setattr(region_module.torch, "frombuffer", fail_frombuffer)

    with pytest.raises(RuntimeError, match="base tensor failed"):
        _make_region(iid, barrier=lambda: None, unlink_owner=False)

    assert len(mapped_objects) == 1
    assert mapped_objects[0].closed
    with pytest.raises(OSError):
        os.fstat(mapped_fds[0])
    assert not os.path.exists(path)


def test_initialize_buffer_failure_closes_mapping(iid, monkeypatch):
    """A failed base buffer setup must not keep the mmap exported."""
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    real_mmap = mmap.mmap
    mapped_fds: list[int] = []
    mapped_objects: list[mmap.mmap] = []

    def record_mmap(fd, *args, **kwargs):
        mapped_fds.append(fd)
        mapped_obj = real_mmap(fd, *args, **kwargs)
        mapped_objects.append(mapped_obj)
        return mapped_obj

    def fail_initialize(self, rank, cpu_page_size):
        raise RuntimeError("initialize buffer failed")

    monkeypatch.setattr(region_module.mmap, "mmap", record_mmap)
    monkeypatch.setattr(SharedOffloadRegion, "_initialize_buffer", fail_initialize)

    with pytest.raises(RuntimeError, match="initialize buffer failed"):
        _make_region(iid, barrier=lambda: None, unlink_owner=False)

    assert len(mapped_objects) == 1
    assert mapped_objects[0].closed
    with pytest.raises(OSError):
        os.fstat(mapped_fds[0])
    assert not os.path.exists(path)


def test_unlink_owner_tolerates_path_removed_by_peer(iid):
    """An already-unlinked path is a successful ownership handoff."""
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    region = _make_region(iid, barrier=lambda: os.unlink(path))
    try:
        assert not os.path.exists(path)
    finally:
        region.cleanup()
        _cleanup_file(path)


@pytest.mark.parametrize("populate_shard", [None, (0, 1)])
def test_barrier_failure_unlinks_local_owner_and_raises(iid, populate_shard):
    """A failed rendezvous must remove the local owner's file and re-raise, not
    leave a stub that wedges the next start in _wait_for_file_size."""
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    with pytest.raises(RuntimeError, match="peer died"):
        _make_region(
            iid,
            barrier=MagicMock(side_effect=RuntimeError("peer died")),
            populate_shard=populate_shard,
        )
    assert not os.path.exists(path)


def test_join_only_refuses_to_create(iid):
    """A join-only opener removes the empty file it won with O_EXCL."""
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    with pytest.raises(RuntimeError, match="must already exist"):
        _make_region(iid, join_only=True, unlink_owner=True, populate=False)
    assert not os.path.exists(path)


def test_join_only_maps_an_existing_file(iid, tmp_path, monkeypatch):
    """A join-only opener maps a file someone else already created."""
    monkeypatch.setattr(region_module, "SHM_PATH", str(tmp_path))
    monkeypatch.setattr(memory_module, "SHM_PATH", str(tmp_path))
    path = tmp_path / f"vllm_offload_{iid}.mmap"
    with path.open("xb") as existing:
        existing.truncate(4 * PAGE_SIZE)

    with _region(iid, unlink_owner=False, join_only=True, populate=False):
        assert path.exists()


@pytest.mark.parametrize("barrier", [None, lambda: None], ids=["no-barrier", "barrier"])
def test_joiner_owner_unlinks_ready_file(iid, tmp_path, monkeypatch, barrier):
    """The designated owner must unlink even if the creator has already exited."""
    monkeypatch.setattr(region_module, "SHM_PATH", str(tmp_path))
    monkeypatch.setattr(memory_module, "SHM_PATH", str(tmp_path))
    path = tmp_path / f"vllm_offload_{iid}.mmap"
    with path.open("xb") as stale:
        stale.truncate(4 * PAGE_SIZE)

    with _region(iid, barrier=barrier, unlink_owner=True):
        assert not path.exists()


def test_joiner_preserves_replacement_after_open(iid, tmp_path, monkeypatch):
    """Once the opened file is fully sized, a replacement at the same path
    must survive the owner's unlink."""
    path = tmp_path / "region.mmap"
    path.write_bytes(bytes(4 * PAGE_SIZE))
    original = path.stat()
    real_fstat = os.fstat
    replaced = False

    def fstat_then_replace(fd):
        nonlocal replaced
        stat_result = real_fstat(fd)
        if (
            not replaced
            and stat_result.st_dev == original.st_dev
            and stat_result.st_ino == original.st_ino
            and stat_result.st_size >= 4 * PAGE_SIZE
        ):
            replaced = True
            path.unlink()
            path.write_bytes(b"replacement")
        return stat_result

    monkeypatch.setattr(os, "fstat", fstat_then_replace)
    with _region(iid, mmap_path=str(path), unlink_owner=True, populate=False):
        assert replaced
        assert path.read_bytes() == b"replacement"


@pytest.mark.parametrize("replicated", [False, True])
def test_mp_barrier_unlinks_file_and_survives_sigkill(iid, replicated):
    """With a real cross-process barrier every worker maps one shared inode,
    the name is gone while they run, and SIGKILL leaks nothing."""
    num_workers = 2
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    ctx = get_mp_context()
    barrier = ctx.Barrier(num_workers)
    done_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_barrier_construct_and_hold,
            args=(iid, rank, num_workers, barrier, rank + 1, done_queue, replicated),
        )
        for rank in range(num_workers)
    ]
    try:
        for p in procs:
            p.start()
        results = [done_queue.get(timeout=30) for _ in range(num_workers)]
        for r in results:
            assert r["error"] is None, f"rank {r['rank']}: {r['error']}"
        assert len({r["inode"] for r in results}) == 1, "workers split onto two files"
        assert not any(r["path_exists"] for r in results)
        assert all(r["contents_match"] for r in results)
        assert sum(r["populate_calls"] for r in results) == num_workers
        assert not os.path.exists(path)
    finally:
        for p in procs:
            p.kill()  # SIGKILL: no cleanup() runs
            p.join(timeout=10)

    assert not os.path.exists(path), "SIGKILL must not leak the file"
    with _region(iid, unlink_owner=False) as restarted:
        assert os.path.exists(restarted.mmap_path), "restart must create a new file"


@pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="requires /dev/shm")
@pytest.mark.parametrize("local_world_size", [4, 2])
def test_mp_hisparse_host_pool_is_shared_per_node(iid, local_world_size):
    """TP ranks map one HiSparse host pool per node, created, fully populated
    by that node's ranks and written by its leader; SIGKILL leaks none."""
    tp_size = 4
    num_nodes = tp_size // local_world_size
    ctx = get_mp_context()
    barrier = ctx.Barrier(tp_size)
    done_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_mp_hisparse_allocate_and_hold,
            args=(iid, rank, local_world_size, barrier, done_queue),
        )
        for rank in range(tp_size)
    ]

    def leaked_files() -> list[str]:
        return [f for f in os.listdir("/dev/shm") if f"hisparse_{iid}_" in f]

    try:
        for p in procs:
            p.start()
        results = [done_queue.get(timeout=30) for _ in range(tp_size)]
        for r in results:
            assert r["error"] is None, f"rank {r['rank']}: {r['error']}"
        nodes: dict[int, list[dict]] = {}
        for r in results:
            nodes.setdefault(r["leader"], []).append(r)
        assert sorted(nodes) == list(range(0, tp_size, local_world_size))
        assert len({r["inode"] for r in results}) == num_nodes
        for node in nodes.values():
            assert len({r["inode"] for r in node}) == 1
            covered = sorted(span for r in node for span in r["populated"])
            assert sum(length for _, length in covered) == node[0]["total_size"]
            assert covered[0][0] == 0
        assert all(r["contents_match"] for r in results)
        assert not any(r["path_exists"] for r in results)
    finally:
        for p in procs:
            p.kill()  # SIGKILL: no cleanup() runs
            p.join(timeout=10)

    assert leaked_files() == [], "SIGKILL must not leak the files"


@pytest.mark.parametrize(
    "failure_phase,populate_shard",
    [("shm", None), ("memory", None)]
    + [
        (phase, (0, 1))
        for phase in ("shm", "memory", "probe", "population", "population_view")
    ],
)
def test_setup_failure_before_barrier_releases_peers(
    iid, monkeypatch, failure_phase, populate_shard
):
    """A worker that dies before the rendezvous must still arrive at the
    barrier, or its peers block in the collective until it times out."""
    failure = MagicMock(side_effect=ValueError("setup failed"))
    memory_check = failure if failure_phase == "memory" else None
    if failure_phase == "shm":
        monkeypatch.setattr(region_module, "check_shm_free_space", failure)
    elif failure_phase in ("probe", "population", "population_view"):

        def populate(mm, offset, length):
            failure(memoryview(mm) if failure_phase == "population_view" else None)

        monkeypatch.setattr(
            region_module,
            "_get_populate_write_fn",
            failure if failure_phase == "probe" else lambda mm: populate,
        )
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    seen_at_barrier = []
    barrier = MagicMock(
        side_effect=lambda: seen_at_barrier.append(os.path.exists(path))
    )

    with pytest.raises(ValueError, match="setup failed"):
        SharedOffloadRegion(
            engine_id=iid,
            num_chunks=1,
            rank=0,
            kv_bytes_per_chunk=PAGE_SIZE,
            cpu_page_size=PAGE_SIZE,
            barrier=barrier,
            creator_memory_check=memory_check,
            populate_shard=populate_shard,
            unlink_owner=True,
        )

    assert barrier.call_count == (2 if populate_shard is not None else 1)
    assert seen_at_barrier == (
        [False] * barrier.call_count
        if failure_phase in ("shm", "memory")
        else [True, False]
    )


def test_mmap_failure_unlinks_initialized_file_before_releasing_peers(iid, monkeypatch):
    """A failed initialization must drop its file before arriving
    at the barrier, so the next start does not land on a stale file."""
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    monkeypatch.setattr("mmap.mmap", MagicMock(side_effect=OSError("mmap")))
    seen_at_barrier = []

    with pytest.raises(OSError, match="mmap"):
        _make_region(iid, barrier=lambda: seen_at_barrier.append(os.path.exists(path)))

    assert seen_at_barrier == [False], "file must be gone before peers release"


@pytest.mark.parametrize("failure_phase", ["shm", "population"])
def test_barrier_release_failure_keeps_original_error(iid, monkeypatch, failure_phase):
    """When releasing the peers fails too, the setup error that explains the
    failure must be the one that propagates."""
    import vllm.v1.kv_offload.cpu.shared_offload_region as region

    failure = MagicMock(side_effect=RuntimeError("setup failed"))
    if failure_phase == "shm":
        monkeypatch.setattr(region, "check_shm_free_space", failure)
    else:
        monkeypatch.setattr(region, "_get_populate_write_fn", lambda mm: failure)

    barrier = MagicMock(
        side_effect=[None, TimeoutError("barrier")]
        if failure_phase == "population"
        else TimeoutError("barrier")
    )
    with pytest.raises(RuntimeError, match="setup failed"):
        _make_region(
            iid,
            barrier=barrier,
            populate_shard=(0, 1) if failure_phase == "population" else None,
        )

    assert barrier.call_count == (2 if failure_phase == "population" else 1)
    assert not os.path.exists(f"/dev/shm/vllm_offload_{iid}.mmap")


# ---------------------------------------------------------------------------
# Layer-major layout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("second_page", [3 * PAGE_SIZE // 2, 3 * PAGE_SIZE // 4])
def test_layer_major_pin_cut_backtracks_to_previous_slab(iid, second_page):
    """The target can precede the first aligned block end of its slab."""
    limit = 2 * PAGE_SIZE
    sizes = (PAGE_SIZE // 2, second_page)
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=3,
        rank=0,
        kv_bytes_per_chunk=limit,
        cpu_page_size=sum(sizes),
        private=True,
        unlink_owner=True,
        populate=False,
        layer_major=True,
        tensor_page_sizes=sizes,
    )
    try:
        for size in sizes:
            region.create_next_worker_view(size)
        ranges = list(region.iter_layer_major_pin_ranges(limit, worker_slot_only=False))
        # With 4 KiB pages the 8192 target must backtrack to 4096.
        assert ranges[:2] == [(0, PAGE_SIZE), (PAGE_SIZE, limit)]
        if second_page == 3 * PAGE_SIZE // 2:
            # The last two 6144-byte blocks meet at 18432, off the page grid.
            assert ranges[2:] == [(3 * PAGE_SIZE, 3 * PAGE_SIZE)]
        else:
            assert all(length <= limit for _, length in ranges)
        assert sum(length for _, length in ranges) == region.total_size_bytes
    finally:
        region.cleanup()


def test_layer_major_views_are_contiguous_and_disjoint(iid):
    """In layer-major mode, each tensor gets a contiguous (num_chunks, page)
    slab with stride (page, 1), and multiple tensors never overlap."""
    num_chunks = 6
    t0_size = PAGE_SIZE
    t1_size = 2 * PAGE_SIZE
    cpu_page_size = t0_size + t1_size

    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=num_chunks,
        rank=0,
        kv_bytes_per_chunk=cpu_page_size,
        cpu_page_size=cpu_page_size,
        private=True,
        unlink_owner=True,
        layer_major=True,
    )
    try:
        assert region.layer_major
        t0 = region.create_next_worker_view(t0_size)
        t1 = region.create_next_worker_view(t1_size)

        assert t0.shape == (num_chunks, t0_size)
        assert t0.stride() == (t0_size, 1)
        assert t0.is_contiguous()
        assert t0.storage_offset() == 0

        assert t1.shape == (num_chunks, t1_size)
        assert t1.stride() == (t1_size, 1)
        assert t1.is_contiguous()
        assert t1.storage_offset() == num_chunks * t0_size

        # Write distinct values to every view and confirm zero aliasing.
        t0.fill_(11)
        t1.fill_(22)
        assert torch.all(t0 == 11)
        assert torch.all(t1 == 22)

        # Single contiguous worker slot range covering all tensor slabs.
        worker_bytes = num_chunks * cpu_page_size
        assert list(region.iter_worker_slot_ranges()) == [(0, worker_bytes)]

        # Overflow guard must raise without mutating _worker_offset.
        saved_offset = region._worker_offset
        with pytest.raises(AssertionError):
            region.create_next_worker_view(1)
        assert region._worker_offset == saved_offset
    finally:
        region.cleanup()


def test_layer_major_rejects_chunk_major_apis(iid):
    """create_kv_memoryview() and create_canonical_view() require
    chunk-major rows and must fail loudly on a layer-major region."""
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=4,
        rank=0,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        private=True,
        unlink_owner=True,
        layer_major=True,
    )
    try:
        with pytest.raises(ValueError, match="chunk-major"):
            region.create_kv_memoryview()
        with pytest.raises(ValueError, match="chunk-major"):
            region.create_canonical_view(0, PAGE_SIZE)
    finally:
        region.cleanup()


@pytest.mark.parametrize(
    ("num_chunks", "page_ratios", "expect_layer_major"),
    [
        # 2, 16, 2 KiB (at 4 KiB pages) with odd chunks leaves no slack to
        # page-align the 16 KiB slab -> SharedOffloadRegion falls back.
        (65, (0.5, 4.0, 0.5), False),
        # Same sizes with even chunks need zero slab padding -> layer-major.
        (64, (0.5, 4.0, 0.5), True),
        # Odd chunks with row-alignment slack fit the aligned 16 KiB slab.
        (65, (0.5, 4.0, 0.25), True),
    ],
)
def test_layer_major_falls_back_when_aligned_slabs_do_not_fit(
    iid,
    num_chunks: int,
    page_ratios: tuple[float, ...],
    expect_layer_major: bool,
):
    """SharedOffloadRegion owns the layer-major fit check and falls back to
    chunk-major when aligned slab starts exceed the worker's area."""
    tensor_page_sizes = [int(r * PAGE_SIZE) for r in page_ratios]
    cpu_page_size = sum(tensor_page_sizes)
    row_bytes = ((cpu_page_size + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    region = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=num_chunks,
        rank=0,
        kv_bytes_per_chunk=row_bytes,
        cpu_page_size=cpu_page_size,
        private=True,
        unlink_owner=True,
        populate=False,
        layer_major=True,
        tensor_page_sizes=tensor_page_sizes,
    )
    try:
        assert region.layer_major is expect_layer_major
        views = [region.create_next_worker_view(sz) for sz in tensor_page_sizes]
        expected_strides = (
            [(sz, 1) for sz in tensor_page_sizes]
            if expect_layer_major
            else [(row_bytes, 1) for _ in tensor_page_sizes]
        )
        assert [v.stride() for v in views] == expected_strides
    finally:
        region.cleanup()


@pytest.mark.parametrize(
    ("r0_ratios", "r1_ratios", "r1_passes_sizes"),
    [
        ((1.0, 0.5), (1.0, 0.5), True),
        # Heterogeneous per-rank page orders: rank 0 alone would fit aligned
        # layer-major while rank 1 would not; both must fall back together.
        ((1.0, 0.5, 0.5), (0.5, 1.0, 0.5), True),
        # One-sided tensor_page_sizes=None must not bypass fallback either.
        ((1.0,), (1.0,), False),
    ],
)
def test_shared_layer_major_fallback_is_consistent_across_ranks(
    iid,
    r0_ratios: tuple[float, ...],
    r1_ratios: tuple[float, ...],
    r1_passes_sizes: bool,
):
    """In a multi-slot shared region, every rank falls back to chunk-major
    together regardless of per-rank page order or omitted tensor_page_sizes."""
    num_chunks = 3
    r0_sizes = [int(r * PAGE_SIZE) for r in r0_ratios]
    r1_sizes = [int(r * PAGE_SIZE) for r in r1_ratios]
    cpu_page_size = sum(r0_sizes)
    assert sum(r1_sizes) == cpu_page_size
    kv_bytes_per_chunk = 2 * cpu_page_size

    r0 = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=num_chunks,
        rank=0,
        kv_bytes_per_chunk=kv_bytes_per_chunk,
        cpu_page_size=cpu_page_size,
        unlink_owner=False,
        populate=False,
        layer_major=True,
        tensor_page_sizes=r0_sizes,
    )
    r1 = SharedOffloadRegion(
        engine_id=iid,
        num_chunks=num_chunks,
        rank=1,
        kv_bytes_per_chunk=kv_bytes_per_chunk,
        cpu_page_size=cpu_page_size,
        unlink_owner=False,
        populate=False,
        layer_major=True,
        tensor_page_sizes=r1_sizes if r1_passes_sizes else None,
    )
    try:
        assert not r0.layer_major
        assert not r1.layer_major
        r0_views = [r0.create_next_worker_view(sz) for sz in r0_sizes]
        r1_views = [r1.create_next_worker_view(sz) for sz in r1_sizes]
        for i, v in enumerate(r0_views):
            v.fill_(10 + i)
        for i, v in enumerate(r1_views):
            v.fill_(20 + i)
        for i, v in enumerate(r0_views):
            assert torch.all(v == 10 + i)
        for i, v in enumerate(r1_views):
            assert torch.all(v == 20 + i)
    finally:
        r1.cleanup()
        r0.cleanup()
        _cleanup_file(f"/dev/shm/vllm_offload_{iid}.mmap")

def test_smaps_thp_eligible(tmp_path, monkeypatch):
    smaps = tmp_path / "smaps"
    smaps.write_text(
        "00400000-00600000 rw-s 00000000 00:01 1 /dev/shm/a\n"
        "Size: 2048 kB\n"
        "Anonymous: 0 kB\n"
        "AnonHugePages: 0 kB\n"
        "THPeligible: 0\n"
        "00600000-00800000 rw-s 00000000 00:01 2 /dev/shm/b\n"
        "Size: 2048 kB\n"
        "Anonymous: 0 kB\n"
        "THPeligible: 1\n",
        encoding="ascii",
    )
    monkeypatch.setattr(region_module, "_SMAPS_PATH", str(smaps))

    assert region_module._smaps_thp_eligible(0x400000, 0x200000) is False
    assert region_module._smaps_thp_eligible(0x600000, 0x200000) is True
    assert region_module._smaps_thp_eligible(0x400000, 0x400000) is True
    assert region_module._smaps_thp_eligible(0x800000, 0x1000) is None


def test_smaps_thp_eligible_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(region_module, "_SMAPS_PATH", str(tmp_path / "missing"))
    assert region_module._smaps_thp_eligible(0x400000, 0x200000) is None


@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        ("default", False),
        pytest.param(
            "thp",
            True,
            marks=pytest.mark.skipif(
                not sys.platform.startswith("linux")
                or getattr(mmap, "MADV_HUGEPAGE", None) is None,
                reason="THP requires Linux mmap.MADV_HUGEPAGE",
            ),
        ),
    ],
)
def test_parse_use_thp(backend, expected):
    assert region_module.parse_use_thp({"cpu_memory_backend": backend}) is expected


@pytest.mark.parametrize("backend", ["hugepages", "shm"])
def test_parse_use_thp_rejects_unknown_backend(backend):
    with pytest.raises(ValueError, match="Invalid cpu_memory_backend"):
        region_module.parse_use_thp({"cpu_memory_backend": backend})


def test_parse_use_thp_rejects_non_linux(monkeypatch):
    monkeypatch.setattr("sys.platform", "darwin")
    with pytest.raises(ValueError, match="only supported on Linux"):
        region_module.parse_use_thp({"cpu_memory_backend": "thp"})


def test_enable_thp_restores_process_flag_on_madvise_failure(monkeypatch):
    restored = []
    monkeypatch.setattr(region_module, "_MADV_HUGEPAGE", -1)
    monkeypatch.setattr(region_module, "_thp_pmd_size", lambda: 2 << 20)
    monkeypatch.setattr(region_module, "_clear_process_thp_disable", lambda: True)
    monkeypatch.setattr(
        region_module, "_restore_process_thp_disable", lambda: restored.append(True)
    )
    mapping = mmap.mmap(-1, 4 << 20)
    try:
        with pytest.raises(RuntimeError, match="Could not request") as exc_info:
            region_module._enable_thp(mapping, len(mapping))
    finally:
        mapping.close()
    assert restored == [True]
    assert "huge=" not in str(exc_info.value)


def test_enable_thp_warns_when_mapping_is_not_eligible(monkeypatch, caplog):
    monkeypatch.setattr(region_module, "_MADV_HUGEPAGE", 14)
    monkeypatch.setattr(region_module, "_thp_pmd_size", lambda: 2 << 20)
    monkeypatch.setattr(region_module, "_clear_process_thp_disable", lambda: False)
    monkeypatch.setattr(
        region_module, "_smaps_thp_eligible", lambda _address, _length: False
    )
    mapping = mmap.mmap(-1, 4 << 20)
    try:
        with caplog.at_level("WARNING", logger=region_module.logger.name):
            region_module._enable_thp(mapping, len(mapping))
    finally:
        mapping.close()
    assert any("THPeligible: 0" in record.message for record in caplog.records)


def test_enable_thp_skips_region_smaller_than_pmd(monkeypatch):
    monkeypatch.setattr(region_module, "_MADV_HUGEPAGE", 14)
    monkeypatch.setattr(region_module, "_thp_pmd_size", lambda: 2 << 20)
    monkeypatch.setattr(
        region_module,
        "_clear_process_thp_disable",
        MagicMock(side_effect=AssertionError("must not clear PR_SET_THP_DISABLE")),
    )
    mapping = mmap.mmap(-1, mmap.PAGESIZE)
    try:
        region_module._enable_thp(mapping, len(mapping))
    finally:
        mapping.close()


THP_CONFIG = CPUOffloadMemoryConfig(backend=CPUOffloadMemoryBackend.THP)


def test_thp_restored_before_failed_barrier(iid, monkeypatch):
    restore = MagicMock()
    monkeypatch.setattr(region_module, "_clear_process_thp_disable", lambda: True)
    monkeypatch.setattr(region_module, "_restore_process_thp_disable", restore)
    monkeypatch.setattr(region_module, "_thp_pmd_size", lambda: PAGE_SIZE)

    def fail_barrier():
        restore.assert_called_once()
        raise RuntimeError("barrier failed")

    with pytest.raises(RuntimeError, match="barrier failed"):
        _make_region(iid, memory_config=THP_CONFIG, barrier=fail_barrier)
    restore.assert_called_once()


def test_overlapping_thp_scopes_restore_once(monkeypatch):
    clear = MagicMock(return_value=True)
    restore = MagicMock()
    monkeypatch.setattr(region_module, "_clear_process_thp_disable", clear)
    monkeypatch.setattr(region_module, "_restore_process_thp_disable", restore)
    with (
        pytest.raises(RuntimeError, match="population failed"),
        region_module._thp_scope(),
    ):
        with region_module._thp_scope():
            clear.assert_called_once()
        restore.assert_not_called()
        raise RuntimeError("population failed")
    restore.assert_called_once()


def test_region_restores_thp_before_cleanup(iid, monkeypatch):
    restore = MagicMock()
    monkeypatch.setattr(region_module, "_clear_process_thp_disable", lambda: True)
    monkeypatch.setattr(region_module, "_restore_process_thp_disable", restore)
    monkeypatch.setattr(region_module, "_enable_thp", lambda *_: None)
    with _region(iid, memory_config=THP_CONFIG) as region:
        restore.assert_called_once()
        region.prefault(0, PAGE_SIZE)
        assert restore.call_count == 2
    assert restore.call_count == 2


def test_region_requests_thp_when_enabled(iid, monkeypatch):
    calls = []
    monkeypatch.setattr(
        region_module,
        "_enable_thp",
        lambda _mmap_obj, total_size, offset=0: calls.append((total_size, offset)),
    )

    with _region(iid, memory_config=THP_CONFIG) as region:
        assert region.use_thp
        total_size = region.total_size_bytes
        mmap_offset = region._mmap_offset

    assert calls == [(total_size, mmap_offset)]


def test_thp_region_aligns_base_and_segment_starts(iid, monkeypatch):
    alignment = 2 << 20
    monkeypatch.setattr(region_module, "_thp_pmd_size", lambda: alignment)
    monkeypatch.setattr(region_module, "_MIN_SEGMENT_BYTES", PAGE_SIZE)
    monkeypatch.setattr(
        region_module,
        "_enable_thp",
        lambda _mmap_obj, total_size, offset=0: None,
    )

    with _region(
        iid,
        memory_config=THP_CONFIG,
        num_chunks=4,
        num_workers=1,
        cpu_page_size=1 << 20,
        num_segments=4,
    ) as region:
        assert len(region._segments) == 2
        assert all(offset % alignment == 0 for _, offset, _ in region._segments)
        assert region.base_tensor.data_ptr() % alignment == 0
        assert region._mmap_offset % PAGE_SIZE == 0


def test_thp_worker_and_scheduler_views_share_logical_byte_zero(iid, monkeypatch):
    """A nonzero mmap offset must not shift worker/canonical views into padding."""
    alignment = 2 << 20
    monkeypatch.setattr(region_module, "_thp_pmd_size", lambda: alignment)
    monkeypatch.setattr(
        region_module,
        "_enable_thp",
        lambda _mmap_obj, total_size, offset=0: None,
    )

    # Force a nonzero _mmap_offset while keeping a legal PMD alignment. If the
    # OS returns an aligned mapping, shift the address used to compute the
    # offset (mapping and _base slicing still use the actual mmap address).
    real_ctypes = region_module.ctypes
    real_addressof = real_ctypes.addressof
    addressof_state = {"calls": 0}

    class _CtypesProxy:
        def __getattr__(self, name):
            return getattr(real_ctypes, name)

        def addressof(self, obj):
            address = real_addressof(obj)
            addressof_state["calls"] += 1
            if addressof_state["calls"] == 1 and address % alignment == 0:
                return address + PAGE_SIZE
            return address

    monkeypatch.setattr(region_module, "ctypes", _CtypesProxy())
    path = f"/dev/shm/vllm_offload_{iid}.mmap"
    kwargs = dict(
        engine_id=iid,
        num_chunks=4,
        kv_bytes_per_chunk=PAGE_SIZE,
        cpu_page_size=PAGE_SIZE,
        num_segments=1,
        unlink_owner=False,
        populate=False,
        mmap_path=path,
        memory_config=THP_CONFIG,
    )
    scheduler = worker = None
    try:
        addressof_state["calls"] = 0
        scheduler = SharedOffloadRegion(rank=None, **kwargs)
        addressof_state["calls"] = 0
        worker = SharedOffloadRegion(rank=0, **kwargs)
        assert scheduler._mmap_offset != 0
        assert worker._mmap_offset != 0

        worker_view = worker.create_next_worker_view(PAGE_SIZE)
        scheduler_view = scheduler.create_kv_memoryview()
        assert worker_view.data_ptr() == worker.base_tensor.data_ptr()
        worker_view[0, 0] = 42
        assert scheduler_view[0, 0] == 42

        canonical_view = worker.create_canonical_view(0, PAGE_SIZE)
        canonical_view[0, 0] = 43
        assert scheduler_view[0, 0] == 43
    finally:
        if worker is not None:
            worker.cleanup()
        if scheduler is not None:
            scheduler.cleanup()
        _cleanup_file(path)


def test_region_does_not_request_thp_by_default(iid, monkeypatch):
    monkeypatch.setattr(
        region_module,
        "_enable_thp",
        MagicMock(side_effect=AssertionError("THP must stay opt-in")),
    )

    with _region(iid) as region:
        assert not region.use_thp


HUGE_CONFIG = CPUOffloadMemoryConfig.from_extra_config(
    {"cpu_memory_backend": "hugetlbfs", "cpu_memory_path": "/mnt/huge"}
)


def test_hugetlbfs_region_rounds_mapping_and_keeps_logical_view(iid, tmp_path):
    mmap_path = str(tmp_path / "vllm_offload_hugetlb.mmap")
    with _region(
        iid,
        num_chunks=1,
        cpu_page_size=PAGE_SIZE,
        mmap_path=mmap_path,
        memory_config=HUGE_CONFIG,
        populate=False,
    ) as region:
        assert region.use_hugetlbfs
        assert region.total_size_bytes == PAGE_SIZE
        assert region.mapped_size_bytes == 2 << 20
        assert region.base_tensor.numel() == PAGE_SIZE
        assert os.path.getsize(mmap_path) == 2 << 20


def test_hugetlbfs_mmap_enomem_raises_actionable_error(iid, tmp_path, monkeypatch):
    def fail_mmap(*args, **kwargs):
        raise OSError(errno.ENOMEM, "No space left on device")

    monkeypatch.setattr(region_module.mmap, "mmap", fail_mmap)
    mmap_path = str(tmp_path / "vllm_offload_hugetlb.mmap")

    with pytest.raises(RuntimeError, match="HugeTLB pages"):
        _make_region(
            iid,
            num_chunks=1,
            cpu_page_size=PAGE_SIZE,
            mmap_path=mmap_path,
            memory_config=HUGE_CONFIG,
        )


def test_relocated_region_cleanup(iid, tmp_path):
    config = CPUOffloadMemoryConfig(path=str(tmp_path))
    region = _make_region(iid, memory_config=config, unlink_owner=False)
    try:
        assert os.path.exists(config.mmap_path(iid))
    finally:
        region.cleanup()
    assert not os.path.exists(config.mmap_path(iid))


@pytest.mark.parametrize("err", [errno.ENOMEM, errno.ENOSPC, errno.EFAULT])
def test_hugetlbfs_prefault_failure(err, iid, tmp_path, monkeypatch):
    mapping = MagicMock()
    mapping.madvise.side_effect = OSError(err, os.strerror(err))
    with pytest.raises(RuntimeError, match="HugeTLB pages"):
        region_module._populate_hugetlbfs(mapping, 0, PAGE_SIZE)

    with _region(
        iid, mmap_path=str(tmp_path / "huge"), memory_config=HUGE_CONFIG, populate=False
    ) as region:
        assert region._population_method().func is region_module._populate_hugetlbfs
        monkeypatch.setattr(region_module, "_libc_madvise", lambda: lambda *_: -1)
        monkeypatch.setattr(region_module.ctypes, "get_errno", lambda: err)
        with pytest.raises(RuntimeError, match="HugeTLB pages"):
            region.prefault(0, PAGE_SIZE)


def test_hugetlbfs_prefault_falls_back_to_fallocate_on_einval(
    iid, tmp_path, monkeypatch
):
    calls = []

    def fake_fallocate(fd, offset, length, hugepage_size):
        calls.append((fd, offset, length, hugepage_size))

    monkeypatch.setattr(region_module, "_fallocate_hugetlbfs", fake_fallocate)
    mapping = MagicMock()
    mapping.madvise.side_effect = OSError(errno.EINVAL, os.strerror(errno.EINVAL))
    region_module._populate_hugetlbfs(
        mapping, 3 * PAGE_SIZE, PAGE_SIZE, fd=7, hugepage_size=2 << 20
    )
    assert calls == [(7, 3 * PAGE_SIZE, PAGE_SIZE, 2 << 20)]

    with _region(
        iid, mmap_path=str(tmp_path / "huge"), memory_config=HUGE_CONFIG, populate=False
    ) as region:
        assert region._population_method().func is region_module._populate_hugetlbfs
        monkeypatch.setattr(region_module, "_libc_madvise", lambda: lambda *_: -1)
        monkeypatch.setattr(region_module.ctypes, "get_errno", lambda: errno.EINVAL)
        calls.clear()
        expected = (
            region.fd,
            region._mmap_offset + PAGE_SIZE,
            PAGE_SIZE,
            region.hugepage_size,
        )
        region.prefault(PAGE_SIZE, PAGE_SIZE)
    assert calls == [expected]


@pytest.mark.parametrize("err", [errno.ENOMEM, errno.ENOSPC])
def test_fallocate_hugetlbfs_reports_pool_exhaustion(err, monkeypatch):
    monkeypatch.setattr(region_module, "_libc_fallocate", lambda: lambda *_: -1)
    monkeypatch.setattr(region_module.ctypes, "get_errno", lambda: err)
    with pytest.raises(RuntimeError, match="HugeTLB pages"):
        region_module._fallocate_hugetlbfs(3, 0, PAGE_SIZE, 2 << 20)


def test_fallocate_hugetlbfs_retries_on_eintr(monkeypatch):
    calls = []

    def fake_fallocate(fd, mode, offset, length):
        calls.append((fd, mode, offset, length))
        return -1 if len(calls) == 1 else 0

    monkeypatch.setattr(region_module, "_libc_fallocate", lambda: fake_fallocate)
    monkeypatch.setattr(region_module.ctypes, "get_errno", lambda: errno.EINTR)
    region_module._fallocate_hugetlbfs(3, 0, PAGE_SIZE, 2 << 20)
    assert calls == [(3, 0, 0, 2 << 20), (3, 0, 0, 2 << 20)]


def test_fallocate_hugetlbfs_aligns_range(monkeypatch):
    calls = []

    def fake_fallocate(fd, mode, offset, length):
        calls.append((fd, mode, offset, length))
        return 0

    monkeypatch.setattr(region_module, "_libc_fallocate", lambda: fake_fallocate)
    region_module._fallocate_hugetlbfs(3, PAGE_SIZE, PAGE_SIZE, 2 << 20)
    assert calls == [(3, 0, 0, 2 << 20)]
