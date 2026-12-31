# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for PosixFSOffloadingWorker and fs_local_per_rank."""

import ctypes
import os
import time
from collections.abc import Sequence

import numpy as np
import pytest
import torch

from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CompletedTransfer,
    DevicePointers,
    LookupResult,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.engines.base import CopyBatch, CopyEngine, CopyStream
from vllm.v1.kv_offload.cpu.platforms.base import (
    DeviceRuntime,
    RuntimeCapabilities,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs import posix_worker as posix_worker_module
from vllm.v1.kv_offload.fs import worker as fs_worker_module
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
from vllm.v1.kv_offload.fs.factory import FSWorkerFactory
from vllm.v1.kv_offload.fs.posix_worker import PosixFSOffloadingWorker
from vllm.v1.kv_offload.fs.spec import FSOffloadingSpec
from vllm.v1.kv_offload.fs.worker import DEFAULT_DIRECT_IO_THREADS


class DeferredHostCopyStream(CopyStream):
    """Fake CopyStream that only materializes copies inside synchronize().

    If PosixFSOffloadingWorker reads the staging buffer before calling
    synchronize() on D2H, or completes a load before calling synchronize() on
    H2D, destination memory stays untouched and round-trip assertions fail.
    """

    def __init__(self, engine: "DeferredHostCopyEngine") -> None:
        self._engine = engine
        self._pending: list[tuple[int, int, int]] = []
        self.aborted = 0
        self.synchronized = 0

    def wait_for_compute(self) -> None:
        pass

    def make_compute_wait(self) -> None:
        pass

    def wait_for(self, previous: CopyStream) -> None:
        pass

    def submit(self, batch: CopyBatch, num_ops: int) -> None:
        self._engine.submissions += 1
        if self._engine.fail_submit is not None:
            raise self._engine.fail_submit
        self._pending = [
            (
                int(batch.src_ptrs[i]),
                int(batch.dst_ptrs[i]),
                int(batch.sizes[i]),
            )
            for i in range(num_ops)
        ]

    def abort(self) -> None:
        self.aborted += 1
        self._pending.clear()

    def done(self) -> bool:
        return not self._pending

    def synchronize(self) -> None:
        self.synchronized += 1
        if self._engine.fail_sync is not None:
            self._pending.clear()
            raise self._engine.fail_sync
        for src, dst, size in self._pending:
            ctypes.memmove(dst, src, size)
        self._pending.clear()

    def elapsed_seconds(self) -> float | None:
        return 0.001


class DeferredHostCopyEngine(CopyEngine):
    def __init__(self, *, device_to_cpu: bool) -> None:
        self.device_to_cpu = device_to_cpu
        self.streams: list[DeferredHostCopyStream] = []
        self.submissions = 0
        self.closed = False
        self.fail_submit: RuntimeError | None = None
        self.fail_sync: RuntimeError | None = None

    def new_stream(self) -> CopyStream:
        stream = DeferredHostCopyStream(self)
        self.streams.append(stream)
        return stream

    def new_batch(self, num_ops: int) -> CopyBatch:
        return CopyBatch(
            src_ptrs=np.zeros(num_ops, dtype=np.uint64),
            dst_ptrs=np.zeros(num_ops, dtype=np.uint64),
            sizes=np.zeros(num_ops, dtype=np.int64),
        )

    def close(self) -> None:
        self.closed = True


class FakeHostRuntime(DeviceRuntime):
    capabilities = RuntimeCapabilities(cpu_offload=True)

    def __init__(self) -> None:
        self.d2h: DeferredHostCopyEngine | None = None
        self.h2d: DeferredHostCopyEngine | None = None

    def create_copy_engine(
        self,
        *,
        device_to_cpu: bool,
        host_memory_is_pinned: bool,
        page_sizes: Sequence[int],
    ) -> CopyEngine:
        engine = DeferredHostCopyEngine(device_to_cpu=device_to_cpu)
        if device_to_cpu:
            self.d2h = engine
        else:
            self.h2d = engine
        return engine


def _make_kv_caches(
    device: str | torch.device = "cpu",
    page_sizes: tuple[int, ...] = (512, 256),
    num_blocks: int = 4,
) -> CanonicalKVCaches:
    tensors = [
        CanonicalKVCacheTensor(
            tensor=torch.zeros(num_blocks, ps, dtype=torch.uint8, device=device),
            page_size_bytes=ps,
        )
        for ps in page_sizes
    ]
    refs = [
        [
            CanonicalKVCacheRef(tensor_idx=i, page_size_bytes=ps)
            for i, ps in enumerate(page_sizes)
        ]
    ]
    return CanonicalKVCaches(tensors=tensors, group_data_refs=refs)


def _device_ptrs_for_blocks(
    kv_caches: CanonicalKVCaches,
    blocks: Sequence[int],
    block_index_start: int = 0,
) -> DevicePointers:
    ptrs: list[int] = []
    sizes: list[int] = []
    for ref in kv_caches.group_data_refs[0]:
        tensor = kv_caches.tensors[ref.tensor_idx].tensor
        for b in blocks:
            ptrs.append(tensor[b].data_ptr())
            sizes.append(ref.page_size_bytes)
    return DevicePointers(
        ptrs=np.asarray(ptrs, dtype=np.uint64),
        sizes=np.asarray(sizes, dtype=np.uint64),
        group_block_counts=(len(blocks),),
        group_data_ref_counts=(len(kv_caches.group_data_refs[0]),),
        block_indices=(block_index_start,),
    )


def _make_mapper(root_dir: str, blocks_per_file: int = 2) -> FileMapper:
    return FileMapper(
        root_dir=root_dir,
        model_name="test-model",
        tokens_per_hash=16,
        blocks_per_file=blocks_per_file,
        tp_size=2,
        pp_size=1,
        pcp_size=1,
        dcp_size=1,
        rank=0,
        dtype="float16",
        kv_cache_layout="LBNHC",
    )


@pytest.fixture
def fake_runtime(monkeypatch: pytest.MonkeyPatch) -> FakeHostRuntime:
    runtime = FakeHostRuntime()
    monkeypatch.setattr(posix_worker_module, "get_device_runtime", lambda: runtime)
    monkeypatch.setattr(fs_worker_module.torch, "Event", torch.cpu.Event)
    return runtime


def _files_under(root) -> list[str]:
    return sorted(
        os.path.relpath(os.path.join(d, f), root)
        for d, _, files in os.walk(root)
        for f in files
    )


def test_submit_store_and_load_roundtrip_fences_dma_and_fsyncs(
    tmp_path, fake_runtime: FakeHostRuntime, monkeypatch: pytest.MonkeyPatch
):
    fsynced_fds: list[int] = []
    replaced: list[tuple[str, str]] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def record_fsync(fd: int) -> None:
        assert not replaced, "os.fsync must run before os.replace"
        fsynced_fds.append(fd)
        real_fsync(fd)

    def record_replace(src: str, dst: str) -> None:
        assert fsynced_fds, "os.replace ran before os.fsync"
        replaced.append((src, dst))
        real_replace(src, dst)

    monkeypatch.setattr(posix_worker_module.os, "fsync", record_fsync)
    monkeypatch.setattr(fs_worker_module.os, "replace", record_replace)

    kv_caches = _make_kv_caches(page_sizes=(512, 256), num_blocks=4)
    for t_idx, kv_t in enumerate(kv_caches.tensors):
        for b in range(4):
            kv_t.tensor[b].fill_((t_idx + 1) * 37 + b)
    expected = [kv_t.tensor.clone() for kv_t in kv_caches.tensors]

    worker = FSWorkerFactory.create_worker(
        {"fs_backend": "posix", "posix_max_io_threads": 2},
        file_mapper=_make_mapper(str(tmp_path), blocks_per_file=2),
        blocks_per_file=2,
        device=torch.device("cpu"),
        kv_caches=kv_caches,
        root_dir=str(tmp_path),
    )
    assert isinstance(worker, PosixFSOffloadingWorker)
    try:
        key = make_offload_key(b"roundtrip-key", 0)
        ptrs = _device_ptrs_for_blocks(kv_caches, [1, 2])
        assert worker.submit_store(1, ptrs, FSLoadStoreSpec([key]))
        worker.make_compute_wait({1})
        [store_res] = worker.get_finished()
        assert store_res.success
        assert store_res.transfer_size == 2 * (512 + 256)
        assert len(fsynced_fds) == 1
        assert len(replaced) == 1
        assert list(tmp_path.rglob("*.tmp")) == []

        # Duplicate store skips existing file without running another D2H copy.
        assert fake_runtime.d2h is not None
        d2h_before = fake_runtime.d2h.submissions
        assert worker.submit_store(2, ptrs, FSLoadStoreSpec([key]))
        worker.make_compute_wait({2})
        [dup_res] = worker.get_finished()
        assert dup_res.success
        assert dup_res.transfer_size == 0
        assert fake_runtime.d2h.submissions == d2h_before

        # Zero destination blocks, then load back and verify H2D completion.
        for kv_t in kv_caches.tensors:
            kv_t.tensor.zero_()
        assert worker.submit_load(3, FSLoadStoreSpec([key]), ptrs)
        worker.wait({3})
        [load_res] = worker.get_finished()
        assert load_res.success
        assert load_res.transfer_size == 2 * (512 + 256)
        for b in (1, 2):
            for kv_t, exp in zip(kv_caches.tensors, expected, strict=True):
                assert torch.equal(kv_t.tensor[b], exp[b])
    finally:
        worker.shutdown()
        assert fake_runtime.d2h is not None and fake_runtime.d2h.closed
        assert fake_runtime.h2d is not None and fake_runtime.h2d.closed


def test_copy_failure_aborts_stream_and_cleans_temp_file(
    tmp_path, fake_runtime: FakeHostRuntime
):
    kv_caches = _make_kv_caches(page_sizes=(256,), num_blocks=2)
    worker = PosixFSOffloadingWorker(
        file_mapper=_make_mapper(str(tmp_path), blocks_per_file=1),
        blocks_per_file=1,
        device=torch.device("cpu"),
        kv_caches=kv_caches,
        root_dir=str(tmp_path),
        extra_config={"posix_max_io_threads": 1},
    )
    try:
        assert fake_runtime.d2h is not None
        fake_runtime.d2h.fail_submit = RuntimeError("DMA fault")
        key = make_offload_key(b"fault-key", 0)
        ptrs = _device_ptrs_for_blocks(kv_caches, [0])
        assert worker.submit_store(1, ptrs, FSLoadStoreSpec([key]))
        worker.make_compute_wait({1})
        [res] = worker.get_finished()
        assert not res.success
        assert sum(s.aborted for s in fake_runtime.d2h.streams) == 1
        assert _files_under(tmp_path) == []
    finally:
        worker.shutdown()


def test_write_errors_and_replace_race_clean_up_temp_files(
    tmp_path, fake_runtime: FakeHostRuntime, monkeypatch: pytest.MonkeyPatch
):
    kv_caches = _make_kv_caches(page_sizes=(256,), num_blocks=2)
    mapper = _make_mapper(str(tmp_path), blocks_per_file=1)
    worker = PosixFSOffloadingWorker(
        file_mapper=mapper,
        blocks_per_file=1,
        device=torch.device("cpu"),
        kv_caches=kv_caches,
        root_dir=str(tmp_path),
        extra_config={"posix_max_io_threads": 1},
    )
    try:
        ptrs = _device_ptrs_for_blocks(kv_caches, [0])
        bad_key = make_offload_key(b"disk-full", 0)
        monkeypatch.setattr(
            posix_worker_module.os,
            "pwrite",
            lambda fd, data, off: (_ for _ in ()).throw(OSError("disk full")),
        )
        assert worker.submit_store(1, ptrs, FSLoadStoreSpec([bad_key]))
        worker.make_compute_wait({1})
        [bad_res] = worker.get_finished()
        assert not bad_res.success
        assert _files_under(tmp_path) == []

        monkeypatch.undo()
        monkeypatch.setattr(
            posix_worker_module, "get_device_runtime", lambda: fake_runtime
        )
        monkeypatch.setattr(fs_worker_module.torch, "Event", torch.cpu.Event)

        race_key = make_offload_key(b"replace-race", 0)
        race_path = mapper.get_file_name(race_key)
        os.makedirs(os.path.dirname(race_path), exist_ok=True)

        def fail_exists(src: str, dst: str) -> None:
            with open(dst, "wb") as f:
                f.write(b"x" * 256)
            raise FileExistsError("already published")

        monkeypatch.setattr(fs_worker_module.os, "replace", fail_exists)
        assert worker.submit_store(2, ptrs, FSLoadStoreSpec([race_key]))
        worker.make_compute_wait({2})
        [race_res] = worker.get_finished()
        assert race_res.success
        assert race_res.transfer_size == 256
        assert list(tmp_path.rglob("*.tmp")) == []
    finally:
        worker.shutdown()


def test_short_file_fails_load_and_is_removed(tmp_path, fake_runtime: FakeHostRuntime):
    kv_caches = _make_kv_caches(page_sizes=(512,), num_blocks=2)
    mapper = _make_mapper(str(tmp_path), blocks_per_file=1)
    worker = PosixFSOffloadingWorker(
        file_mapper=mapper,
        blocks_per_file=1,
        device=torch.device("cpu"),
        kv_caches=kv_caches,
        root_dir=str(tmp_path),
        extra_config={"posix_max_io_threads": 1},
    )
    try:
        key = make_offload_key(b"truncated-key", 0)
        path = mapper.get_file_name(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"short")
        ptrs = _device_ptrs_for_blocks(kv_caches, [0])
        assert worker.submit_load(1, FSLoadStoreSpec([key]), ptrs)
        with pytest.raises(OSError, match="short pread"):
            worker.wait({1})
        [res] = worker.get_finished()
        assert not res.success
        assert not os.path.exists(path)
    finally:
        worker.shutdown()


def test_unsupported_platform_raises_at_worker_init(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    class NoOffloadRuntime(DeviceRuntime):
        capabilities = RuntimeCapabilities(cpu_offload=False)

        def create_copy_engine(self, **kwargs):
            raise AssertionError("unreachable")

    monkeypatch.setattr(
        posix_worker_module, "get_device_runtime", lambda: NoOffloadRuntime()
    )
    with pytest.raises(RuntimeError, match="POSIX FS offloading is not supported"):
        PosixFSOffloadingWorker(
            file_mapper=_make_mapper(str(tmp_path)),
            blocks_per_file=1,
            device=torch.device("cpu"),
            kv_caches=_make_kv_caches(),
            root_dir=str(tmp_path),
            extra_config={},
        )


def test_default_io_threads_matches_sibling_backends(
    tmp_path, fake_runtime: FakeHostRuntime
):
    worker = PosixFSOffloadingWorker(
        file_mapper=_make_mapper(str(tmp_path)),
        blocks_per_file=1,
        device=torch.device("cpu"),
        kv_caches=_make_kv_caches(),
        root_dir=str(tmp_path),
        extra_config={},
    )
    try:
        assert fake_runtime.d2h is not None
        assert len(fake_runtime.d2h.streams) == DEFAULT_DIRECT_IO_THREADS
    finally:
        worker.shutdown()


def _resolve_lookup(manager, key: OffloadKey, ctx: ReqContext) -> LookupResult:
    step_end = ScheduleEndContext(
        new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
    )
    deadline = time.monotonic() + 10.0
    while (res := manager.lookup([key], ctx)[0]) is LookupResult.RETRY:
        assert time.monotonic() < deadline, "disk lookup did not resolve"
        manager.on_schedule_end(step_end)
        time.sleep(0.01)
    return res


def test_fs_local_per_rank_public_lookup_and_failed_load_recovery(tmp_path):
    """When only rank 0's local file exists at TP=2, shared lookup misses while
    fs_local_per_rank hits; if rank 1's missing shard later fails the async
    load, on_step_end forgets the key so the next request recomputes and
    re-stores it."""
    key = make_offload_key(b"tp2-local-key", 0)
    extra_base = {"root_dir": str(tmp_path), "fs_backend": "posix"}
    assert FSWorkerFactory.get_worker_cls(extra_base) is PosixFSOffloadingWorker
    keys_allowed = FSOffloadingSpec.get_extra_config_keys(extra_base)
    assert {"posix_max_io_threads", "fs_local_per_rank"} <= keys_allowed

    spec_local = FSOffloadingSpec(
        make_offloading_config(
            spec_name="FSOffloadingSpec",
            cpu_bytes_to_use=None,
            rank=0,
            world_size=2,
            tp_size=2,
            replicated_layout=False,
            extra_config={**extra_base, "fs_local_per_rank": True},
        )
    )
    spec_shared = FSOffloadingSpec(
        make_offloading_config(
            spec_name="FSOffloadingSpec",
            cpu_bytes_to_use=None,
            rank=0,
            world_size=2,
            tp_size=2,
            replicated_layout=False,
            extra_config={**extra_base, "fs_local_per_rank": False},
        )
    )

    # Write only rank 0's shard file on disk (rank 1's shard is absent).
    r0_path = spec_local.file_mapper.get_file_name(key)
    os.makedirs(os.path.dirname(r0_path), exist_ok=True)
    with open(r0_path, "wb") as f:
        f.write(b"rank0-shard")

    mgr_shared = spec_shared.get_manager(None)
    mgr_local = spec_local.get_manager(None)
    try:
        assert (
            _resolve_lookup(mgr_shared, key, ReqContext(req_id="shared-req"))
            is LookupResult.MISS
        )
        assert (
            _resolve_lookup(mgr_local, key, ReqContext(req_id="local-req-1"))
            is LookupResult.HIT
        )

        # Simulate rank 1 failing the async load because its local shard was
        # missing, then remove rank 0's stale shard: the manager forgets the
        # key and re-admits it for storage.
        os.remove(r0_path)
        mgr_local.on_step_end(
            StepEndContext(
                transfers=[
                    CompletedTransfer(
                        [key],
                        [16],
                        ReqContext(req_id="local-req-1"),
                        trigger=None,
                        success=False,
                    )
                ]
            )
        )
        next_ctx = ReqContext(req_id="local-req-2")
        assert _resolve_lookup(mgr_local, key, next_ctx) is LookupResult.MISS
        prep = mgr_local.prepare_store(
            [key], [16], next_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert prep is not None and prep.keys_to_store == [key]
    finally:
        mgr_shared.shutdown()
        mgr_local.shutdown()


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="Requires CUDA, ROCm, or XPU accelerator for production DMA copy path",
)
def test_posix_worker_device_roundtrip(tmp_path):
    """Exercise the unmocked production DeviceRuntime + CopyEngine + pinned
    staging path end-to-end on accelerator device tensors."""
    device = torch.device(f"{current_platform.device_type}:0")
    kv_caches = _make_kv_caches(device=device, page_sizes=(4096, 2048), num_blocks=4)
    for t_idx, kv_t in enumerate(kv_caches.tensors):
        pattern = (
            torch.arange(kv_t.tensor.numel(), dtype=torch.int64, device=device)
            .remainder(251)
            .to(torch.uint8)
        )
        kv_t.tensor.copy_(pattern.view_as(kv_t.tensor) ^ ((t_idx + 1) * 19))
    expected = [kv_t.tensor.clone() for kv_t in kv_caches.tensors]

    spec = FSOffloadingSpec(
        make_offloading_config(
            spec_name="FSOffloadingSpec",
            cpu_bytes_to_use=None,
            blocks_per_chunk=2,
            extra_config={
                "root_dir": str(tmp_path),
                "fs_backend": "posix",
                "posix_max_io_threads": 2,
            },
        )
    )
    worker = spec.get_worker(kv_caches)
    try:
        key = make_offload_key(b"gpu-roundtrip", 0)
        ptrs = _device_ptrs_for_blocks(kv_caches, [0, 3])
        assert worker.submit_store(1, ptrs, FSLoadStoreSpec([key]))
        worker.make_compute_wait({1})
        [store_res] = worker.get_finished()
        assert store_res.success
        assert store_res.transfer_size == 2 * (4096 + 2048)

        for kv_t in kv_caches.tensors:
            kv_t.tensor.zero_()
        torch.accelerator.synchronize()

        assert worker.submit_load(2, FSLoadStoreSpec([key]), ptrs)
        worker.wait({2})
        [load_res] = worker.get_finished()
        assert load_res.success
        for b in (0, 3):
            for kv_t, exp in zip(kv_caches.tensors, expected, strict=True):
                assert torch.equal(kv_t.tensor[b], exp[b])
    finally:
        worker.shutdown()
