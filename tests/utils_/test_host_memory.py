# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import errno
import logging
import mmap
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils import host_memory

from ..utils import create_new_process_for_each_test


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm only")
@create_new_process_for_each_test("spawn")
def test_failed_registration_does_not_fail_next_kernel():
    """A failed (un)registration must not leave its error pending for the next
    kernel launch check to raise."""
    tensor = torch.empty(1 << 20, dtype=torch.uint8)
    host_memory.pin_tensor(tensor)
    try:
        # Registering the same range again fails on CUDA and ROCm.
        with pytest.raises(RuntimeError, match="Host memory registration failed"):
            host_memory.pin_tensor(tensor)
        x = torch.arange(1024, device="cuda", dtype=torch.float32)
        assert (x * 2).sum().item() == 1023 * 1024
    finally:
        host_memory.unpin_tensor(tensor)
    with pytest.raises(RuntimeError, match="Host memory unregistration failed"):
        host_memory.unpin_tensor(tensor)
    assert torch.ones(8, device="cuda").sum().item() == 8


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm only")
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("huge_pages", [False, True])
def test_allocate_registered_host_memory_exact_size(huge_pages):
    """Exact-size registered host bytes (no power-of-two rounding), pinned."""
    torch.zeros(1, device="cuda")  # init the CUDA runtime for is_pinned()
    n = 1 << 20
    table = host_memory.allocate_registered_host_memory(n, huge_pages=huge_pages)
    assert table is not None
    assert table.is_pinned()
    assert table.nbytes == n
    table[0] = 42
    table[-1] = 7
    assert int(table[0]) == 42 and int(table[-1]) == 7


def test_allocate_registered_host_memory_zero_size():
    assert host_memory.allocate_registered_host_memory(0) is None


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm only")
@create_new_process_for_each_test("spawn")
def test_allocate_registered_host_memory_register_failure(monkeypatch):
    """A failed cudaHostRegister falls back to None (caller uses pin_memory)."""
    monkeypatch.setattr(host_memory, "register_host_range", lambda ptr, n: 1)
    assert host_memory.allocate_registered_host_memory(1 << 20) is None
    assert torch.ones(8, device="cuda").sum().item() == 8


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm only")
@create_new_process_for_each_test("spawn")
def test_allocate_registered_host_memory_not_pinned(monkeypatch):
    """If CUDA does not pin the range, fall back to None (no private copy)."""
    monkeypatch.setattr(host_memory, "register_host_range", lambda ptr, n: 0)
    assert host_memory.allocate_registered_host_memory(1 << 20) is None


def _thp_enabled() -> bool:
    try:
        with open("/sys/kernel/mm/transparent_hugepage/enabled") as f:
            return "[never]" not in f.read()
    except OSError:
        return False


@pytest.mark.skipif(
    not current_platform.is_cuda_alike() or not _thp_enabled(),
    reason="CUDA/ROCm with transparent huge pages enabled",
)
@create_new_process_for_each_test("spawn")
def test_allocate_registered_host_memory_huge_page_coverage():
    """huge_pages faults the mapping into anonymous huge pages before pinning."""
    from ..utils import anon_huge_pages_bytes

    torch.zeros(1, device="cuda")  # init the CUDA runtime for is_pinned()
    n = 64 << 20
    table = host_memory.allocate_registered_host_memory(n, huge_pages=True)
    assert table is not None
    try:
        assert anon_huge_pages_bytes(table.data_ptr(), table.data_ptr() + n) >= 0.9 * n
        # The production coverage reader agrees with the independent smaps walk.
        mapped, huge = host_memory.huge_page_coverage(table.data_ptr(), n)
        assert mapped == n
        assert huge == anon_huge_pages_bytes(table.data_ptr(), table.data_ptr() + n)
        assert huge >= 0.9 * n
    finally:
        del table


class _FakeMadvise:
    """Stand-in for libc.madvise: replays (rc, errno) and records each call."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.argtypes = None

    def __call__(self, ptr, length, advice):
        self.calls.append((ptr, length, advice))
        rc, err = self.script.pop(0)
        ctypes.set_errno(err)
        return rc


def _patch_madvise(monkeypatch, script):
    fake = _FakeMadvise(script)
    monkeypatch.setattr(
        host_memory.ctypes, "CDLL", lambda *a, **k: SimpleNamespace(madvise=fake)
    )
    sleeps: list[float] = []
    monkeypatch.setattr(host_memory.time, "sleep", sleeps.append)
    return fake, sleeps


def test_collapse_huge_pages_retries_eagain_then_succeeds(monkeypatch):
    """EAGAIN is retryable: a chunk folds on the third try after two sleeps."""
    fake, sleeps = _patch_madvise(
        monkeypatch, [(1, errno.EAGAIN), (1, errno.EAGAIN), (0, 0)]
    )
    host_memory.collapse_huge_pages(0x1000, 1 << 20)
    assert len(fake.calls) == 3
    assert all(c[2] == host_memory.MADV_COLLAPSE for c in fake.calls)
    assert sleeps == [1.0, 1.0]


@pytest.mark.parametrize("err", [errno.EINVAL, errno.ENOMEM])
def test_collapse_huge_pages_permanent_errno_does_not_retry(monkeypatch, err):
    """Only EAGAIN is retryable; every other errno is permanent (one call)."""
    fake, sleeps = _patch_madvise(monkeypatch, [(1, err)])
    host_memory.collapse_huge_pages(0x1000, 1 << 20)
    assert len(fake.calls) == 1
    assert sleeps == []


def test_collapse_huge_pages_eagain_exhausted_warns(monkeypatch, caplog):
    """Three EAGAINs give up on the chunk and warn once."""
    fake, sleeps = _patch_madvise(monkeypatch, [(1, errno.EAGAIN)] * 3)
    test_logger = init_logger("test.collapse_eagain_exhausted")
    monkeypatch.setattr(host_memory, "logger", test_logger)
    caplog.set_level(logging.WARNING, logger=test_logger.name)
    host_memory.collapse_huge_pages(0x1000, 1 << 20)
    assert len(fake.calls) == 3
    assert sleeps == [1.0, 1.0]
    assert "MADV_COLLAPSE failed" in caplog.text


def test_collapse_huge_pages_keeps_1gib_chunks_and_retries_per_chunk(monkeypatch):
    """Chunking stays at 1 GiB and a retry only replays its own chunk."""
    chunk = 1 << 30
    n = 2 * chunk + (1 << 20)
    fake, sleeps = _patch_madvise(
        monkeypatch,
        [(1, errno.EAGAIN), (0, 0), (0, 0), (1, errno.EINVAL)],
    )
    host_memory.collapse_huge_pages(0x1000, n)
    assert [c[1] for c in fake.calls] == [chunk, chunk, chunk, 1 << 20]
    assert [c[0] for c in fake.calls] == [
        0x1000,
        0x1000,
        0x1000 + chunk,
        0x1000 + 2 * chunk,
    ]
    assert sleeps == [1.0]


def test_huge_page_coverage_reads_resident_and_huge_bytes():
    """Coverage reports Rss and AnonHugePages of the range, scaled by the
    fraction of each VMA it covers."""
    n = 8 << 20
    mm = mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    # Production flags keep the mapping its own VMA (no merge with neighbors).
    mm.madvise(mmap.MADV_DONTFORK)
    host_memory.exclude_from_core_dump(mm)
    owner = np.frombuffer(mm, dtype=np.uint8)
    try:
        ptr = owner.ctypes.data
        # An empty range has no coverage.
        assert host_memory.huge_page_coverage(ptr, 0) == (0, 0)
        owner[:: mmap.PAGESIZE] = 0
        mapped, huge = host_memory.huge_page_coverage(ptr, n)
        assert mapped == n
        assert huge % (2 << 20) == 0  # AnonHugePages is 2 MiB-granular
        sub_mapped, sub_huge = host_memory.huge_page_coverage(ptr, n // 2)
        assert sub_mapped == n // 2
        assert sub_huge <= huge
    finally:
        del owner
        mm.close()


def test_huge_page_coverage_partial_range_is_proportional():
    """A partially faulted VMA scales its totals by the queried overlap, not
    the clamp that attributed all residency to any subrange."""
    n = 8 << 20
    mm = mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    # Production flags keep the mapping its own VMA (no merge with neighbors).
    mm.madvise(mmap.MADV_DONTFORK)
    host_memory.exclude_from_core_dump(mm)
    owner = np.frombuffer(mm, dtype=np.uint8)
    try:
        ptr = owner.ctypes.data
        owner[: n // 2 : mmap.PAGESIZE] = 0  # fault only the first half
        mapped, huge = host_memory.huge_page_coverage(ptr, n)
        assert mapped >= n // 2
        # The untouched second half is half the VMA, so it gets half the
        # VMA's totals rather than everything resident in the first half.
        sub_mapped, sub_huge = host_memory.huge_page_coverage(ptr + n // 2, n // 2)
        assert sub_mapped == mapped // 2
        assert sub_huge == huge // 2
        assert sub_mapped < mapped
    finally:
        del owner
        mm.close()


def test_finalize_huge_pages_measures_without_collapsing(monkeypatch, caplog):
    """Post-load finalize only measures and logs: GUP-pinned pages cannot be
    re-collapsed, and the no-huge-pages warning stays qualitative."""
    table = torch.zeros(4, 3, dtype=torch.bfloat16)
    collapses: list[int] = []
    monkeypatch.setattr(
        host_memory, "collapse_huge_pages", lambda ptr, n: collapses.append(n)
    )
    test_logger = init_logger("test.finalize_measure_only")
    monkeypatch.setattr(host_memory, "logger", test_logger)
    caplog.set_level(logging.INFO, logger=test_logger.name)
    monkeypatch.setattr(
        host_memory, "huge_page_coverage", lambda ptr, n: (table.nbytes, 0)
    )
    host_memory.finalize_huge_pages(table)
    assert "No huge pages" in caplog.text
    assert "slower lookups" in caplog.text
    assert "10x" not in caplog.text
    assert collapses == []
    caplog.clear()
    monkeypatch.setattr(
        host_memory, "huge_page_coverage", lambda ptr, n: (table.nbytes, table.nbytes)
    )
    host_memory.finalize_huge_pages(table)
    assert "in huge pages (100%)" in caplog.text
    assert collapses == []


def test_thp_mode_matches_sysfs():
    """thp_mode parses the active [mode] of transparent_hugepage/enabled."""
    try:
        with open("/sys/kernel/mm/transparent_hugepage/enabled") as f:
            content = f.read()
    except OSError:
        assert host_memory.thp_mode() == ""
    else:
        m = re.search(r"\[(\w+)\]", content)
        assert host_memory.thp_mode() == (m.group(1) if m else "")
