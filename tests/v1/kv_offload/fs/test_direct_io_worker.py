# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the direct-I/O workers (GDS, hipFile) with the vendor library
replaced by a POSIX-backed fake.

The fake turns each library call into plain file I/O on the registered fd and
records it, so the tests cover the workers' own logic (direct-path probe,
temp-file publishing, cleanup) without direct-storage hardware.
"""

import os
import threading
import time
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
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
from vllm.v1.kv_offload.fs.gds import worker as gds_worker
from vllm.v1.kv_offload.fs.gds.cufile_bindings import CUfileBoolConfigParameter
from vllm.v1.kv_offload.fs.hipfile import worker as hipfile_worker
from vllm.v1.kv_offload.fs.hipfile.hipfile_bindings import disable_compat_mode
from vllm.v1.kv_offload.fs.worker import DirectIOFSWorker, FileOp

_PAGE_SIZE = 4096


class Backend(NamedTuple):
    worker_cls: type[DirectIOFSWorker]
    module: object
    # Prefix of the library calls the worker module imports.
    api: str
    # The call that disables compat mode, and the arguments it must get.
    compat_call: str
    compat_args: tuple
    threads_key: str
    hint: str


_BACKENDS = [
    pytest.param(
        Backend(
            gds_worker.GDSOffloadingWorker,
            gds_worker,
            "cuFile",
            "cuFileSetParameterBool",
            (
                CUfileBoolConfigParameter.CUFILE_PARAM_PROPERTIES_ALLOW_COMPAT_MODE,
                False,
            ),
            "gds_max_io_threads",
            "Run `gdscheck -p`",
        ),
        marks=pytest.mark.skipif(
            not current_platform.is_cuda(), reason="GDS offloading requires CUDA"
        ),
        id="gds",
    ),
    pytest.param(
        Backend(
            hipfile_worker.HipFileOffloadingWorker,
            hipfile_worker,
            "hipFile",
            "disable_compat_mode",
            (),
            "hipfile_max_io_threads",
            "Run `ais-check`",
        ),
        marks=pytest.mark.skipif(
            not current_platform.is_rocm(), reason="hipFile offloading requires ROCm"
        ),
        id="hipfile",
    ),
]


class FakeDirectIO:
    """POSIX stand-in for the library bindings a worker uses.

    A "device pointer" is written to the file as `_PAGE_SIZE`-byte chunks
    of its low byte, so tests can tell which op landed where.
    """

    def __init__(self, backend: Backend) -> None:
        self.backend = backend
        self.calls: list[tuple] = []
        self.fail: str | None = None
        self.short: str | None = None

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        module, api = self.backend.module, self.backend.api
        for name in (
            "DriverOpen",
            "DriverClose",
            "HandleRegister",
            "HandleDeregister",
            "Write",
            "Read",
        ):
            monkeypatch.setattr(module, api + name, getattr(self, name))
        monkeypatch.setattr(module, self.backend.compat_call, self.DisableCompat)
        # The real open_direct adds O_DIRECT, which tmpfs rejects.
        monkeypatch.setattr(
            fs_worker, "open_direct", lambda path, flags: os.open(path, flags, 0o644)
        )

    def _maybe_fail(self, name: str) -> None:
        if self.fail == name:
            raise RuntimeError(f"{name} failed: err=5008 (IO_NOT_SUPPORTED)")

    def op_names(self) -> list[str]:
        return [c[0] for c in self.calls]

    def DisableCompat(self, *args) -> None:
        self._maybe_fail("DisableCompat")
        self.calls.append(("DisableCompat", *args))

    def DriverOpen(self) -> None:
        self._maybe_fail("DriverOpen")
        self.calls.append(("DriverOpen",))

    def DriverClose(self) -> None:
        self.calls.append(("DriverClose",))

    def HandleRegister(self, fd: int) -> int:
        return fd

    def HandleDeregister(self, handle: int) -> None:
        pass

    def Write(self, fd: int, dev_ptr: int, size: int, file_offset: int) -> int:
        self._maybe_fail("Write")
        self.calls.append(("Write", dev_ptr, size, file_offset))
        written = os.pwrite(fd, bytes([dev_ptr & 0xFF]) * size, file_offset)
        return written - 1 if self.short == "Write" else written

    def Read(self, fd: int, dev_ptr: int, size: int, file_offset: int) -> int:
        self._maybe_fail("Read")
        self.calls.append(("Read", dev_ptr, size, file_offset))
        read = len(os.pread(fd, size, file_offset))
        return read - 1 if self.short == "Read" else read


@pytest.fixture(params=_BACKENDS)
def backend(request) -> Backend:
    return request.param


@pytest.fixture
def fake(backend, monkeypatch) -> FakeDirectIO:
    fake = FakeDirectIO(backend)
    fake.install(monkeypatch)
    return fake


@pytest.fixture
def kv_caches() -> CanonicalKVCaches:
    tensor = torch.zeros(4, _PAGE_SIZE, dtype=torch.int8, device="cuda")
    return CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=tensor, page_size_bytes=_PAGE_SIZE)],
        group_data_refs=[
            [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=_PAGE_SIZE)]
        ],
    )


@pytest.fixture
def mapper(tmp_path) -> FileMapper:
    return FileMapper(
        root_dir=str(tmp_path / "kv"),
        model_name="test",
        tokens_per_hash=16,
        blocks_per_file=2,
        tp_size=1,
        pp_size=1,
        pcp_size=1,
        dcp_size=1,
        rank=0,
        dtype="float16",
        kv_cache_layout="LBNHC",
    )


def _make_worker(backend, mapper, kv_caches, root_dir) -> DirectIOFSWorker:
    return backend.worker_cls(
        file_mapper=mapper,
        blocks_per_file=2,
        device=kv_caches.tensors[0].tensor.device,
        kv_caches=kv_caches,
        root_dir=str(root_dir),
        extra_config={backend.threads_key: 2},
    )


@pytest.fixture
def worker(fake, mapper, kv_caches, tmp_path) -> Iterator[DirectIOFSWorker]:
    w = _make_worker(fake.backend, mapper, kv_caches, tmp_path)
    fake.calls.clear()
    yield w
    w.shutdown()


def _files_under(root) -> list[str]:
    return sorted(
        os.path.relpath(os.path.join(d, f), root)
        for d, _, files in os.walk(root)
        for f in files
    )


def test_init_disables_compat_mode_then_probes_one_kv_block(
    fake, mapper, kv_caches, tmp_path
):
    """Compat mode is turned off before the driver opens, so the probe cannot
    pass via POSIX fallback. The probe writes and reads back KV block 0 under
    root_dir and leaves no file behind."""
    block = kv_caches.tensors[0].tensor
    w = _make_worker(fake.backend, mapper, kv_caches, tmp_path)

    probe = (block.data_ptr(), _PAGE_SIZE, 0)
    assert fake.calls == [
        ("DisableCompat", *fake.backend.compat_args),
        ("DriverOpen",),
        ("Write", *probe),
        ("Read", *probe),
    ]
    assert _files_under(tmp_path) == []

    w.shutdown()
    assert fake.op_names()[-1] == "DriverClose"


def test_hipfile_compat_mode_is_disabled_over_the_environment(monkeypatch):
    """Compat mode comes from the environment only in hipFile, and forcing it
    overrides disallowing it, so both variables are overwritten."""
    monkeypatch.setenv("HIPFILE_ALLOW_COMPAT_MODE", "true")
    monkeypatch.setenv("HIPFILE_FORCE_COMPAT_MODE", "true")

    disable_compat_mode()

    assert os.environ["HIPFILE_ALLOW_COMPAT_MODE"] == "false"
    assert os.environ["HIPFILE_FORCE_COMPAT_MODE"] == "false"


@pytest.mark.parametrize("backend", _BACKENDS[1:], indirect=True)
@pytest.mark.parametrize(
    "tensor_page, ref_page",
    [(_PAGE_SIZE + 512, _PAGE_SIZE + 512), (_PAGE_SIZE, _PAGE_SIZE - 512)],
)
def test_hipfile_rejects_unaligned_page_sizes_before_opening_the_driver(
    fake, mapper, tmp_path, tensor_page, ref_page
):
    """Transfers on hipFile's direct path must be aligned to 4096 bytes, and
    the probe covers one block of one tensor, so a padded or un-padded page
    size that is not is rejected up front."""
    tensor = torch.zeros(4, tensor_page, dtype=torch.int8, device="cuda")
    kv_caches = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=tensor, page_size_bytes=tensor_page)],
        group_data_refs=[[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=ref_page)]],
    )

    with pytest.raises(ValueError, match="multiple of 4096"):
        _make_worker(fake.backend, mapper, kv_caches, tmp_path)

    assert fake.calls == []


@pytest.mark.parametrize(
    "fail, short, error",
    [
        ("Write", None, "IO_NOT_SUPPORTED"),
        ("Read", None, "IO_NOT_SUPPORTED"),
        (None, "Write", "Write short write"),
        (None, "Read", "Read short read"),
    ],
)
def test_probe_failure_raises_with_hint_and_cleans_up(
    fake, mapper, kv_caches, tmp_path, fail, short, error
):
    """A failed or short probe transfer fails init with the library error and
    the backend's hint, closes the driver, and removes the probe file."""
    fake.fail, fake.short = fail, short

    with pytest.raises(RuntimeError, match="direct-path probe failed") as exc:
        _make_worker(fake.backend, mapper, kv_caches, tmp_path)

    assert error in str(exc.value) and fake.backend.hint in str(exc.value)
    assert fake.op_names()[-1] == "DriverClose"
    assert _files_under(tmp_path) == []


@pytest.mark.parametrize("fail", ["DisableCompat", "DriverOpen"])
def test_driver_setup_failure_does_not_close_unopened_driver(
    fake, mapper, kv_caches, tmp_path, fail
):
    """If compat mode cannot be disabled (e.g. libcufile too old) or the driver
    fails to open, init raises without probing or closing a driver that was
    never opened."""
    fake.fail = fail

    with pytest.raises(RuntimeError, match=fail):
        _make_worker(fake.backend, mapper, kv_caches, tmp_path)

    assert not {"Write", "DriverClose"} & set(fake.op_names())


def test_write_block_publishes_ops_at_their_offsets(worker, tmp_path):
    """Each op is written at its file offset into a temp file that is renamed
    into place, so only the final file remains."""
    path = str(tmp_path / "kv" / "block.bin")
    ops = [
        FileOp(device_ptr=0x11, size_bytes=_PAGE_SIZE, file_offset=_PAGE_SIZE),
        FileOp(device_ptr=0x22, size_bytes=_PAGE_SIZE, file_offset=0),
    ]

    assert worker.write_block(path, ops) == 2 * _PAGE_SIZE

    with open(path, "rb") as f:
        assert f.read() == b"\x22" * _PAGE_SIZE + b"\x11" * _PAGE_SIZE
    assert _files_under(tmp_path) == [os.path.join("kv", "block.bin")]


def test_write_block_skips_existing_file(worker, fake, tmp_path):
    """File names are content hashes, so an existing file is not rewritten."""
    path = tmp_path / "block.bin"
    path.write_bytes(b"existing")

    assert worker.write_block(str(path), [FileOp(0x11, _PAGE_SIZE, 0)]) == 0

    assert path.read_bytes() == b"existing"
    assert "Write" not in fake.op_names()


@pytest.mark.parametrize("fail, short", [("Write", None), (None, "Write")])
def test_write_block_failure_leaves_no_file(worker, fake, tmp_path, fail, short):
    """A failed or short write raises and removes the temp file, so no
    partial block is ever published."""
    fake.fail, fake.short = fail, short

    with pytest.raises(RuntimeError, match="Write"):
        worker.write_block(str(tmp_path / "block.bin"), [FileOp(0x11, _PAGE_SIZE, 0)])

    assert _files_under(tmp_path) == []


def test_read_block_reads_ops_at_their_offsets(worker, fake, tmp_path):
    path = tmp_path / "block.bin"
    path.write_bytes(bytes(2 * _PAGE_SIZE))
    ops = [FileOp(0x11, _PAGE_SIZE, _PAGE_SIZE), FileOp(0x22, _PAGE_SIZE, 0)]

    worker.read_block(str(path), ops)

    assert fake.calls == [
        ("Read", 0x11, _PAGE_SIZE, _PAGE_SIZE),
        ("Read", 0x22, _PAGE_SIZE, 0),
    ]


def test_read_block_short_read_raises(worker, tmp_path):
    """A file shorter than the requested ops (e.g. truncated) fails the load."""
    path = tmp_path / "block.bin"
    path.write_bytes(bytes(_PAGE_SIZE))

    with pytest.raises(RuntimeError, match="Read short read"):
        worker.read_block(str(path), [FileOp(0x11, _PAGE_SIZE, _PAGE_SIZE)])


def _hold_writes(fake: FakeDirectIO, monkeypatch: pytest.MonkeyPatch):
    entered = threading.Event()
    release = threading.Event()
    original = fake.Write

    def _write(fd: int, dev_ptr: int, size: int, file_offset: int) -> int:
        entered.set()
        if not release.wait(timeout=30):
            raise TimeoutError("direct I/O write was not released")
        return original(fd, dev_ptr, size, file_offset)

    monkeypatch.setattr(fake.backend.module, fake.backend.api + "Write", _write)
    return entered, release


def _store_block(
    worker: DirectIOFSWorker,
    block: torch.Tensor,
    job_id: int = 1,
    key: bytes = b"reuseblk",
) -> None:
    device_ptrs = DevicePointers(
        ptrs=np.array([block.data_ptr()], dtype=np.uint64),
        sizes=np.array([_PAGE_SIZE], dtype=np.uint64),
        group_block_counts=(1,),
        group_data_ref_counts=(1,),
        block_indices=(0,),
    )
    assert worker.submit_store(
        job_id, device_ptrs, FSLoadStoreSpec([make_offload_key(key, 0)])
    )


def test_make_compute_wait_returns_before_store_future_done(
    fake, monkeypatch, mapper, kv_caches, tmp_path
):
    """Flush wait returns on the host while the store Future is still running."""
    worker = _make_worker(fake.backend, mapper, kv_caches, tmp_path)
    entered, release = _hold_writes(fake, monkeypatch)
    block = kv_caches.tensors[0].tensor[1]
    block.fill_(0x11)
    torch.accelerator.synchronize()
    returned = threading.Event()
    blocked_on_host = threading.Event()

    def _watchdog() -> None:
        if not returned.wait(timeout=5):
            blocked_on_host.set()
            release.set()

    try:
        _store_block(worker, block)
        assert entered.wait(timeout=5)
        threading.Thread(target=_watchdog, daemon=True).start()
        try:
            worker.make_compute_wait({1})
        finally:
            returned.set()
        assert not blocked_on_host.is_set()
        assert worker.get_finished() == []
        release.set()
        worker.wait({1})
        finished = worker.get_finished()
        assert [(result.job_id, result.success) for result in finished] == [(1, True)]
    finally:
        release.set()
        worker.shutdown()


def test_make_compute_wait_skips_finished_store(worker, kv_caches):
    """A finished store does not stall the compute stream."""
    block = kv_caches.tensors[0].tensor[1]
    block.fill_(0x11)
    torch.accelerator.synchronize()
    _store_block(worker, block)
    worker.wait({1})
    worker.make_compute_wait({1})
    done = torch.Event()
    done.record()
    deadline = time.monotonic() + 1.0
    while not done.query():
        if time.monotonic() > deadline:
            pytest.fail("compute stream waited on an already finished store")
    finished = worker.get_finished()
    assert [(result.job_id, result.success) for result in finished] == [(1, True)]


def test_reused_block_is_not_rewritten_before_store_finishes(
    fake, monkeypatch, mapper, kv_caches, tmp_path
):
    """A compute-stream rewrite of a flushed block waits for the direct write."""
    worker = _make_worker(fake.backend, mapper, kv_caches, tmp_path)
    entered, release = _hold_writes(fake, monkeypatch)
    block = kv_caches.tensors[0].tensor[1]
    block.fill_(0x11)
    torch.accelerator.synchronize()

    try:
        _store_block(worker, block)
        assert entered.wait(timeout=5)
        returned = threading.Event()
        blocked_on_host = threading.Event()

        def _watchdog() -> None:
            if not returned.wait(timeout=5):
                blocked_on_host.set()
                release.set()

        threading.Thread(target=_watchdog, daemon=True).start()
        try:
            worker.make_compute_wait({1})
        finally:
            returned.set()
        assert not blocked_on_host.is_set()
        block.fill_(0x22)
        reuse_done = torch.Event()
        reuse_done.record()

        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            assert not reuse_done.query()

        release.set()
        deadline = time.monotonic() + 10.0
        while not reuse_done.query():
            if time.monotonic() > deadline:
                pytest.fail("compute stream did not resume after the direct write")
        torch.accelerator.synchronize()
        assert int(block[0].item()) == 0x22
        worker.wait({1})
        finished = worker.get_finished()
        assert [(result.job_id, result.success) for result in finished] == [(1, True)]
    finally:
        release.set()
        worker.shutdown()


def test_compute_wait_for_one_job_does_not_wait_for_an_earlier_job(
    fake, monkeypatch, mapper, kv_caches, tmp_path
):
    """Waiting on a later job must not stall behind an earlier unfinished store."""
    worker = _make_worker(fake.backend, mapper, kv_caches, tmp_path)
    held_ptr = kv_caches.tensors[0].tensor[1].data_ptr()
    entered = threading.Event()
    release = threading.Event()
    original = fake.Write

    def _write(fd: int, dev_ptr: int, size: int, file_offset: int) -> int:
        if dev_ptr == held_ptr:
            entered.set()
            if not release.wait(timeout=30):
                raise TimeoutError("direct I/O write was not released")
        return original(fd, dev_ptr, size, file_offset)

    monkeypatch.setattr(fake.backend.module, fake.backend.api + "Write", _write)
    first = kv_caches.tensors[0].tensor[1]
    second = kv_caches.tensors[0].tensor[2]
    first.fill_(0x11)
    second.fill_(0x33)
    torch.accelerator.synchronize()

    try:
        _store_block(worker, first, job_id=1, key=b"earlier")
        assert entered.wait(timeout=5)
        _store_block(worker, second, job_id=2, key=b"laterjob")
        worker.wait({2})

        worker.make_compute_wait({2})
        later_done = torch.Event()
        later_done.record()
        deadline = time.monotonic() + 5.0
        while not later_done.query():
            if time.monotonic() > deadline:
                pytest.fail(
                    "compute wait for the later job stalled on the earlier store"
                )
        release.set()
        worker.wait({1})
    finally:
        release.set()
        worker.shutdown()


def test_flush_preserves_failed_store_for_completion_poll(worker, fake, kv_caches):
    """A store flush fences failed I/O without bypassing failure reporting."""
    tensor = kv_caches.tensors[0].tensor
    device_ptrs = DevicePointers(
        ptrs=np.array([tensor.data_ptr()], dtype=np.uint64),
        sizes=np.array([_PAGE_SIZE], dtype=np.uint64),
        group_block_counts=(1,),
        group_data_ref_counts=(1,),
        block_indices=(0,),
    )
    key = make_offload_key(b"failed-store", 0)
    fake.fail = "Write"
    assert worker.submit_store(1, device_ptrs, FSLoadStoreSpec([key]))
    try:
        worker.make_compute_wait({1})
        torch.accelerator.synchronize()
        results = worker.get_finished()
    finally:
        # Drain a failed flush so fixture teardown does not raise on the Future.
        worker.get_finished()
    assert len(results) == 1
    assert results[0].job_id == 1
    assert not results[0].success
    assert worker.get_finished() == []

    fake.fail = None
    assert worker.submit_store(2, device_ptrs, FSLoadStoreSpec([key]))
    worker.make_compute_wait({2})
    torch.accelerator.synchronize()
    results = worker.get_finished()
    assert len(results) == 1
    assert results[0].job_id == 2
    assert results[0].success

    # A synchronous load must fail before compute can use the destination.
    fake.fail = "Read"
    assert worker.submit_load(3, FSLoadStoreSpec([key]), device_ptrs, expedited=True)
    try:
        with pytest.raises(RuntimeError, match="Read failed"):
            worker.wait({3})
    finally:
        worker.get_finished()


@pytest.mark.parametrize("separate_job", [False, True])
def test_failed_store_flush_waits_for_remaining_io(
    worker, fake, kv_caches, monkeypatch, separate_job
):
    """A failed file must not let compute resume while other I/O is pending."""
    tensor = kv_caches.tensors[0].tensor
    failed_write_done = threading.Event()
    pending_started = threading.Event()
    release_pending = threading.Event()
    original_write = fake.Write

    def write(fd, dev_ptr, size, file_offset):
        if dev_ptr == tensor.data_ptr():
            try:
                raise OSError(28, "No space left on device")
            finally:
                failed_write_done.set()
        pending_started.set()
        assert release_pending.wait(timeout=10)
        return original_write(fd, dev_ptr, size, file_offset)

    monkeypatch.setattr(fake.backend.module, fake.backend.api + "Write", write)

    def pointers(blocks):
        return DevicePointers(
            ptrs=np.array(
                [tensor.data_ptr() + block * _PAGE_SIZE for block in blocks],
                dtype=np.uint64,
            ),
            sizes=np.full(len(blocks), _PAGE_SIZE, dtype=np.uint64),
            group_block_counts=(len(blocks),),
            group_data_ref_counts=(1,),
            block_indices=(0,),
        )

    keys = [make_offload_key(name, 0) for name in (b"failed", b"pending")]
    job_ids = {1, 2} if separate_job else {1}
    try:
        if separate_job:
            assert worker.submit_store(1, pointers([0]), FSLoadStoreSpec(keys[:1]))
            assert worker.submit_store(2, pointers([2]), FSLoadStoreSpec(keys[1:]))
        else:
            # With two blocks per file, three blocks create two completions.
            assert worker.submit_store(1, pointers([0, 1, 2]), FSLoadStoreSpec(keys))

        worker.make_compute_wait(job_ids)
        done_event = torch.Event()
        done_event.record()
        assert failed_write_done.wait(timeout=10)
        assert pending_started.wait(timeout=10)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            assert not done_event.query()
        release_pending.set()
        deadline = time.monotonic() + 10.0
        while not done_event.query():
            if time.monotonic() > deadline:
                pytest.fail("compute stream did not resume after the pending write")
        torch.accelerator.synchronize()
        results = worker.get_finished()
    finally:
        release_pending.set()
        worker.get_finished()

    expected = {1: False, 2: True} if separate_job else {1: False}
    assert {result.job_id: result.success for result in results} == expected
    assert worker.get_finished() == []
