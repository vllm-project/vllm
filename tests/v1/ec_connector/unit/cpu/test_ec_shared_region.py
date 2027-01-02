# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for ECSharedRegion (the mmap substrate)."""

import contextlib
import ctypes
import errno
import mmap
import os
import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.config import ParallelConfig
from vllm.distributed.ec_transfer.ec_connector.cpu import common
from vllm.distributed.ec_transfer.ec_connector.cpu.ec_shared_region import (
    ECSharedRegion,
    _wait_for_file_size,
)
from vllm.platforms import current_platform
from vllm.utils import host_memory


@pytest.fixture(autouse=True)
def _allow_disk_backed_region(monkeypatch):
    """Region tests must work on hosts without /dev/shm (e.g. macOS)."""
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    monkeypatch.setattr(esr.envs, "VLLM_EC_ALLOW_DISK_BACKED_SHM", True, raising=False)


@pytest.fixture
def disk_backed_fallback(monkeypatch, tmp_path):
    """Force the temp-dir path and point it at tmp_path."""
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    real_isdir = os.path.isdir
    monkeypatch.setattr(
        esr.os.path,
        "isdir",
        lambda p: False if p == "/dev/shm" else real_isdir(p),
    )
    monkeypatch.setattr(esr.tempfile, "gettempdir", lambda: str(tmp_path))
    return tmp_path


def _make_region(num_blocks: int = 8, block_size_bytes: int = 64) -> ECSharedRegion:
    return ECSharedRegion(
        engine_id=str(uuid.uuid4()),
        num_blocks=num_blocks,
        block_size_bytes=block_size_bytes,
    )


@pytest.fixture
def region() -> Iterator[ECSharedRegion]:
    r = _make_region()
    yield r
    r.cleanup()


@contextlib.contextmanager
def _region(**kwargs):
    """Context manager: create one region, clean up on exit."""
    r = _make_region(**kwargs)
    try:
        yield r
    finally:
        r.cleanup()


def _page_residency(mmap_obj: mmap.mmap, length: int) -> list[bool]:
    """Return Linux page-residency bits for a writable mmap."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        mincore = libc.mincore
    except AttributeError:
        pytest.skip("mincore is unavailable")

    page_count = (length + mmap.PAGESIZE - 1) // mmap.PAGESIZE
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


# ── mmap sharing between two instances ───────────────────────────────────────


def test_second_instance_opens_existing_file_and_shares_memory():
    instance_id = str(uuid.uuid4())
    r1 = ECSharedRegion(
        engine_id=instance_id,
        num_blocks=4,
        block_size_bytes=64,
    )
    try:
        r2 = ECSharedRegion(
            engine_id=instance_id,
            num_blocks=4,
            block_size_bytes=64,
        )
        try:
            assert r1._is_creator
            assert not r2._is_creator
            # Both map the same physical pages; writes via r1 are visible via r2.
            r1.blocks[0, :4] = torch.tensor([10, 20, 30, 40], dtype=torch.int8)
            assert r2.blocks[0, :4].tolist() == [10, 20, 30, 40]
        finally:
            r2.cleanup()
    finally:
        r1.cleanup()


def test_dense_dp_engines_get_distinct_regions():
    """Dense DP engines reset data_parallel_rank to 0 but share instance_id,
    so the region must be keyed by data_parallel_index."""
    instance_id = str(uuid.uuid4())
    regions = []
    try:
        for dp_index in range(2):
            parallel_config = ParallelConfig(
                data_parallel_size=2, data_parallel_rank=dp_index
            )
            parallel_config.reconfigure_for_independent_dp_rank()
            cfg = MagicMock()
            cfg.instance_id = instance_id
            cfg.parallel_config = parallel_config
            cfg.model_config.dtype = torch.float16
            cfg.model_config.get_inputs_embeds_size.return_value = 8
            cfg.ec_transfer_config.ec_connector_extra_config = {"ec_cpu_bytes": 64}
            regions.append(common.create_ec_shared_region(cfg))

        assert all(r._is_creator for r in regions)
        assert regions[0]._mmap_path != regions[1]._mmap_path
    finally:
        for r in regions:
            r.cleanup()


def test_only_creator_unlinks_file_on_cleanup():
    """Critical contract: if the non-creator unlinks, the creator's mmap path
    becomes a dangling backing file and a third opener would create a new one
    out from under the creator."""
    instance_id = str(uuid.uuid4())
    r1 = ECSharedRegion(
        engine_id=instance_id,
        num_blocks=4,
        block_size_bytes=64,
    )
    path = r1._mmap_path
    r2 = ECSharedRegion(
        engine_id=instance_id,
        num_blocks=4,
        block_size_bytes=64,
    )

    # Non-creator goes away first — file must still be on disk for r1.
    r2.cleanup()
    assert os.path.exists(path), "non-creator cleanup must not unlink the file"

    # Creator goes away — file is removed.
    r1.cleanup()
    assert not os.path.exists(path), "creator cleanup must unlink the file"


def test_cleanup_keeps_a_newer_region_at_the_same_path():
    """A creator whose file name is already gone must not remove the file that
    now uses the path."""
    instance_id = str(uuid.uuid4())
    regions = []
    try:
        for _ in range(2):
            regions.append(
                ECSharedRegion(engine_id=instance_id, num_blocks=4, block_size_bytes=64)
            )
        creator, joined = regions
        joined.unlink()
        newer = ECSharedRegion(engine_id=instance_id, num_blocks=4, block_size_bytes=64)
        regions.append(newer)

        creator.cleanup()
        assert os.path.exists(newer._mmap_path)
    finally:
        for region in regions:
            region.cleanup()


# ── backing directory selection ─────────────────────────────────────────────


def test_prefers_dev_shm_when_available(monkeypatch):
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    monkeypatch.setattr(esr.os.path, "isdir", lambda p: p == "/dev/shm")
    assert esr._default_shm_dir() == "/dev/shm"


def test_region_requires_opt_in_without_dev_shm(monkeypatch):
    """A disk-backed region consumes disk space, so it must be opted into;
    without the opt-in construction fails with an actionable error instead of
    silently using the temp directory."""
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    real_isdir = os.path.isdir
    monkeypatch.setattr(
        esr.os.path,
        "isdir",
        lambda p: False if p == "/dev/shm" else real_isdir(p),
    )
    monkeypatch.setattr(esr.envs, "VLLM_EC_ALLOW_DISK_BACKED_SHM", False, raising=False)

    with pytest.raises(RuntimeError, match="VLLM_EC_ALLOW_DISK_BACKED_SHM"):
        _make_region()


def test_region_falls_back_to_tempdir_without_dev_shm(disk_backed_fallback):
    """Hosts without /dev/shm (e.g. macOS) get a usable shared region when the
    disk-backed fallback is opted into; the file lives in the temp dir."""
    engine_id = "no-dev-shm"
    region = ECSharedRegion(engine_id=engine_id, num_blocks=4, block_size_bytes=64)
    expected = disk_backed_fallback / f"vllm_ec_{engine_id}.mmap"
    try:
        assert region._mmap_path == str(expected)
        assert expected.exists()
        region.blocks[2, 3] = 0x5A
        assert region.blocks[2, 3] == 0x5A
    finally:
        region.cleanup()
    assert not expected.exists(), "creator cleanup must unlink the fallback file"


def test_creator_checks_free_space_before_mapping(monkeypatch):
    """The creator preflights capacity against the actual backing directory
    before sizing the file, so failures name the filesystem and byte count."""
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    calls: list[tuple[int, str]] = []

    def _record(required_bytes, directory):
        calls.append((required_bytes, directory))

    monkeypatch.setattr(esr, "_check_free_space", _record)

    with _region(num_blocks=4, block_size_bytes=64) as region:
        assert calls == [(region.blocks.nbytes, os.path.dirname(region._mmap_path))]


def test_insufficient_backing_space_cleans_up_and_raises(
    monkeypatch, disk_backed_fallback
):
    """When the backing filesystem is too small, fail before the mapping and
    remove the stub file so the next attempt does not wait on it."""
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    req = 4 * 64
    monkeypatch.setattr(
        esr.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(free=req // 2),
    )

    engine_id = str(uuid.uuid4())
    expected = disk_backed_fallback / f"vllm_ec_{engine_id}.mmap"
    with pytest.raises(RuntimeError, match="Insufficient space"):
        ECSharedRegion(engine_id=engine_id, num_blocks=4, block_size_bytes=64)
    assert not expected.exists(), "failed preflight must remove the stub file"


# ── _wait_for_file_size ──────────────────────────────────────────────────────


def test_wait_for_file_size_returns_when_already_big_enough(tmp_path):
    """The fast path: file already at expected size — return immediately."""
    p = tmp_path / "f.bin"
    p.write_bytes(b"\x00" * 128)
    fd = os.open(str(p), os.O_RDONLY)
    try:
        _wait_for_file_size(fd, expected_size=128, timeout=1.0)  # must not raise
    finally:
        os.close(fd)


def test_wait_for_file_size_times_out_when_file_stays_empty(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"")
    fd = os.open(str(p), os.O_RDONLY)
    try:
        with pytest.raises(TimeoutError):
            _wait_for_file_size(fd, expected_size=4096, timeout=0.05)
    finally:
        os.close(fd)


def test_wait_for_file_size_raises_if_creator_unlinks_backing_file(tmp_path):
    """A joiner that opened the inode before the creator failed must not wait
    for the full timeout after the creator unlinks the unsized file."""
    p = tmp_path / "f.bin"
    fd_creator = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    try:
        fd_joiner = os.open(str(p), os.O_RDWR)
        try:
            os.unlink(str(p))
            with pytest.raises(RuntimeError, match="removed before it reached"):
                _wait_for_file_size(fd_joiner, expected_size=4096, timeout=5.0)
        finally:
            os.close(fd_joiner)
    finally:
        os.close(fd_creator)


# ── MADV_POPULATE_WRITE pre-faulting / fallback ──────────────────────────────


def test_madvise_success_selects_madvise_population(monkeypatch):
    """A successful probe must keep using MADV_POPULATE_WRITE — the fallback
    helper must never be invoked on a kernel that accepts the advice.

    Spies on both helpers so we can verify call counts: 1 probe call over a
    single page + 1 populate call over the whole flat region, fallback 0 times.
    """
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    madvise_calls: list[tuple[int, int, int]] = []
    fallback_calls: list[tuple[int, int]] = []

    def _spy_madvise(mm, off, ln):
        madvise_calls.append((off, ln, id(mm)))

    def _spy_fallback(mm, off, ln):
        fallback_calls.append((off, ln))

    monkeypatch.setattr(esr, "_madvise_populate_write", _spy_madvise)
    monkeypatch.setattr(esr, "_fallback_populate_write", _spy_fallback)

    num_blocks, block_size_bytes = 4, mmap.PAGESIZE
    with _region(num_blocks=num_blocks, block_size_bytes=block_size_bytes):
        total = num_blocks * block_size_bytes
        mmap_id = madvise_calls[0][2]
        assert madvise_calls == [
            (0, mmap.PAGESIZE, mmap_id),  # probe
            (0, total, mmap_id),  # flat pre-fault of the whole region
        ]
        assert fallback_calls == [], (
            "native-path constructor must not invoke the fallback helper"
        )


def test_madvise_einval_selects_fallback_for_whole_region(monkeypatch):
    """An EINVAL probe must select the fallback for the whole flat region.

    This is the regression under test: on Linux < 5.14 the constant is absent
    from the `mmap` module, so advice=23 reaches a kernel that rejects it and
    every ECSharedRegion construction used to abort with EINVAL.
    """
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    fallback_calls: list[tuple[int, int]] = []
    real_fallback = esr._fallback_populate_write

    def _raise_einval(mm, off, ln):
        raise OSError(errno.EINVAL, "simulated unsupported kernel")

    def _spy_fallback(mm, off, ln):
        fallback_calls.append((off, ln))
        return real_fallback(mm, off, ln)

    monkeypatch.setattr(esr, "_madvise_populate_write", _raise_einval)
    monkeypatch.setattr(esr, "_fallback_populate_write", _spy_fallback)

    num_blocks, block_size_bytes = 4, mmap.PAGESIZE
    with _region(num_blocks=num_blocks, block_size_bytes=block_size_bytes) as r:
        assert fallback_calls == [(0, num_blocks * block_size_bytes)]
        # Region is still fully usable after taking the fallback path.
        r.blocks[0, :4] = torch.tensor([1, 2, 3, 4], dtype=torch.int8)
        assert r.blocks[0, :4].tolist() == [1, 2, 3, 4]


def test_non_creator_does_not_probe_or_populate(monkeypatch):
    """Only the creator pre-faults. A second opener must not probe the advice
    nor re-touch pages the creator already populated."""
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    instance_id = str(uuid.uuid4())
    r1 = ECSharedRegion(
        engine_id=instance_id, num_blocks=4, block_size_bytes=mmap.PAGESIZE
    )
    try:
        calls: list[str] = []
        monkeypatch.setattr(
            esr,
            "_madvise_populate_write",
            lambda mm, off, ln: calls.append("madvise"),
        )
        monkeypatch.setattr(
            esr,
            "_fallback_populate_write",
            lambda mm, off, ln: calls.append("fallback"),
        )
        r2 = ECSharedRegion(
            engine_id=instance_id, num_blocks=4, block_size_bytes=mmap.PAGESIZE
        )
        try:
            assert not r2._is_creator
            assert calls == []
        finally:
            r2.cleanup()
    finally:
        r1.cleanup()


def test_fallback_populate_write_preserves_bytes_and_faults_pages():
    """Fallback preserves existing bytes and touches every target page.

    `|= 0` rather than `= 0` matters here: a peer worker may already have
    written EC data into the shared mmap before we pre-fault it.
    """
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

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

        esr._fallback_populate_write(mmap_obj, 0, size)

        assert _page_residency(mmap_obj, size) == [True, True, True]
        assert mmap_obj[0] == 0xAB
    finally:
        mmap_obj.close()


def test_madvise_unexpected_oserror_propagates(monkeypatch, disk_backed_fallback):
    """Only EINVAL triggers the fallback.  Other OSErrors (e.g. EIO) must
    propagate out of __init__, not be silently masked by the fallback branch.
    The failed constructor must also remove the backing file it created.
    """
    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    monkeypatch.setattr(
        esr,
        "_madvise_populate_write",
        lambda mm, off, ln: (_ for _ in ()).throw(
            OSError(errno.EIO, "simulated I/O failure")
        ),
    )
    engine_id = str(uuid.uuid4())
    expected = disk_backed_fallback / f"vllm_ec_{engine_id}.mmap"
    with pytest.raises(OSError) as exc_info:
        ECSharedRegion(
            engine_id=engine_id, num_blocks=4, block_size_bytes=mmap.PAGESIZE
        )
    assert exc_info.value.errno == errno.EIO
    assert not expected.exists(), "failed constructor must unlink its backing file"


# ── pin_memory ───────────────────────────────────────────────────────────────


def test_pin_memory_success_sets_flag(region):
    """When cudaHostRegister returns 0, _is_pinned flips to True
    and cleanup will correspondingly call cudaHostUnregister."""
    fake_cudart = MagicMock()
    fake_cudart.cudaHostRegister.return_value = 0
    fake_cudart.cudaHostUnregister.return_value = 0

    with (
        patch.object(current_platform, "is_cuda_alike", return_value=True),
        patch.object(current_platform, "is_xpu", return_value=False),
        patch.object(host_memory, "_cudart", return_value=fake_cudart),
    ):
        region.pin_memory()
        assert region._is_pinned is True
        # cleanup must pair with cudaHostUnregister exactly once.
        region.cleanup()
        fake_cudart.cudaHostUnregister.assert_called_once()


def test_pin_memory_failure_leaves_flag_false():
    """If cudaHostRegister fails (non-zero), don't pretend it succeeded —
    cleanup must NOT call cudaHostUnregister on memory we never registered,
    and the pending error is cleared for the next kernel launch check."""
    r = _make_region()
    try:
        fake_cudart = MagicMock()
        fake_cudart.cudaHostRegister.return_value = 1  # non-zero == error

        with (
            patch.object(current_platform, "is_cuda_alike", return_value=True),
            patch.object(current_platform, "is_xpu", return_value=False),
            patch.object(host_memory, "_cudart", return_value=fake_cudart),
        ):
            r.pin_memory()
            assert r._is_pinned is False
            fake_cudart.cudaGetLastError.assert_called_once_with()
            # Now run cleanup and verify cudaHostUnregister was NOT called.
            r.cleanup()
            fake_cudart.cudaHostUnregister.assert_not_called()
    finally:
        r.cleanup()


@pytest.mark.parametrize("ok", [True, False])
def test_pin_memory_xpu(region, ok):
    """XPU pin_memory registers/unregisters via xpu_host_(un)register."""
    fake_ops_c = MagicMock()
    fake_ops_c.xpu_host_register.return_value = ok
    fake_ops_c.xpu_host_unregister.return_value = True

    with (
        patch.object(current_platform, "is_cuda_alike", return_value=False),
        patch.object(current_platform, "is_xpu", return_value=True),
        patch.object(torch.ops, "_C", fake_ops_c),
    ):
        region.pin_memory()
        assert region._is_pinned is ok
        fake_ops_c.xpu_host_register.assert_called_once_with(
            region._blocks_ptr, region._blocks_nbytes
        )
        region.cleanup()
        if ok:
            fake_ops_c.xpu_host_unregister.assert_called_once_with(region._blocks_ptr)
        else:
            fake_ops_c.xpu_host_unregister.assert_not_called()


def test_pin_memory_noop_without_cuda(region):
    """pin_memory is a no-op when no supported accelerator is available."""
    with (
        patch.object(current_platform, "is_cuda_alike", return_value=False),
        patch.object(current_platform, "is_xpu", return_value=False),
    ):
        region.pin_memory()
        assert region._is_pinned is False


# ── cleanup idempotency ───────────────────────────────────────────────────────


def test_cleanup_is_idempotent(region):
    region.cleanup()
    region.cleanup()  # fixture calls a third time — must not raise


def test_cleanup_keep_mapping_retains_mmap_across_gc():
    import gc
    import weakref

    from vllm.distributed.ec_transfer.ec_connector.cpu import ec_shared_region as esr

    r = _make_region()
    path = r._mmap_path
    mmap_ref = weakref.ref(r._mmap_obj)
    try:
        r.cleanup(keep_mapping=True)
        assert not os.path.exists(path)
        del r
        gc.collect()
        assert mmap_ref() is not None
    finally:
        for kept in list(esr._KEPT_MAPPINGS):
            if mmap_ref() is not None and kept._mmap_obj is mmap_ref():
                esr._KEPT_MAPPINGS.remove(kept)
                kept.cleanup(keep_mapping=False)
