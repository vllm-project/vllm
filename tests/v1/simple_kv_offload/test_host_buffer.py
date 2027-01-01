# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import errno
import mmap
import sys

import pytest

from tests.utils import core_dumped_bytes
from vllm.v1.kv_offload.cpu import shared_offload_region as sor
from vllm.v1.simple_kv_offload import host_buffer
from vllm.v1.simple_kv_offload.host_buffer import (
    alloc_host_buffer,
    parse_hugepage_size,
)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux mm APIs")


@pytest.mark.parametrize(
    "value,expected",
    [(None, None), ("none", None), ("2MB", 2 << 20), ("1gb", 1 << 30)],
)
def test_parse_hugepage_size(value, expected):
    assert parse_hugepage_size(value) == expected


def test_parse_hugepage_size_rejects_unknown():
    with pytest.raises(ValueError, match="cpu_hugepage_block_size"):
        parse_hugepage_size("4KB")


def test_buffer_rounds_up_to_whole_pages():
    buf = alloc_host_buffer(mmap.PAGESIZE + 1)
    assert buf.nbytes == 2 * mmap.PAGESIZE


@pytest.mark.parametrize("hugetlb", [False, True])
def test_buffer_is_left_out_of_core_dumps(hugetlb, hugepage_with_free):
    page = hugepage_with_free(1) if hugetlb else None
    buf = alloc_host_buffer(3 * mmap.PAGESIZE, page)
    start = buf.data_ptr()
    assert core_dumped_bytes(start, start + buf.nbytes) == 0


def test_hugepage_buffer_takes_pages_from_the_pool(free_hugepages, hugepage_with_free):
    page = hugepage_with_free(2)
    free = free_hugepages(page)
    buf = alloc_host_buffer(page + 1, page)
    assert buf.nbytes == 2 * page
    assert free_hugepages(page) <= free - 2


@pytest.mark.parametrize("page", [2 << 20, 1 << 30])
def test_hugepage_buffer_fails_closed_when_pool_is_short(free_hugepages, page):
    free = free_hugepages(page)
    if free < 0:
        pytest.skip(f"no {page >> 20} MiB hugepage pool")
    with pytest.raises(RuntimeError, match="Cannot map"):
        alloc_host_buffer((free + 1) * page, page)


def _real_mmap_without_hugetlb(monkeypatch):
    """Serve HugeTLB requests with real ordinary mappings (CI has no pool),
    recording each requested (length, flags)."""
    requests: list[tuple[int, int]] = []
    real_mmap = mmap.mmap

    def fake_mmap(fileno, length, flags=0, **kwargs):
        requests.append((length, flags))
        return real_mmap(
            fileno, length, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, **kwargs
        )

    monkeypatch.setattr(mmap, "mmap", fake_mmap)
    return requests


def _raise_einval(mm, off, ln):
    raise OSError(errno.EINVAL, "simulated unsupported kernel")


def test_hugepage_buffer_prefaults_per_page_without_populate_write(monkeypatch):
    """Linux < 5.14 rejects MADV_POPULATE_WRITE with EINVAL; a HugeTLB buffer
    must pre-fault one page at a time instead of failing startup.

    The mapping is a real ordinary one standing in for HugeTLB; the selection
    helper and the per-page fallback (spied) are the real ones.
    """
    requests = _real_mmap_without_hugetlb(monkeypatch)
    fallback_calls: list[tuple[int, int]] = []
    real_fallback = sor._fallback_populate_write

    def spy_fallback(mm, off, ln):
        fallback_calls.append((off, ln))
        return real_fallback(mm, off, ln)

    monkeypatch.setattr(sor, "_madvise_populate_write", _raise_einval)
    monkeypatch.setattr(sor, "_fallback_populate_write", spy_fallback)

    page = 2 << 20
    buf = alloc_host_buffer(page, page)

    assert buf.nbytes == page
    length, flags = requests[0]
    assert length == page
    assert flags & host_buffer._MAP_HUGETLB, "must still request HugeTLB pages"
    assert flags >> host_buffer._MAP_HUGE_SHIFT == 21, "size bits encode 2 MiB"
    assert fallback_calls == [(0, page)]


def test_hugepage_buffer_prefaults_with_madvise_when_supported(monkeypatch):
    """Where the advice works, the probe is followed by one full-range madvise
    and the fallback is never invoked."""
    _real_mmap_without_hugetlb(monkeypatch)
    madvise_calls: list[tuple[int, int]] = []
    fallback_calls: list[tuple[int, int]] = []

    def spy_madvise(mm, off, ln):
        madvise_calls.append((off, ln))

    def spy_fallback(mm, off, ln):
        fallback_calls.append((off, ln))

    monkeypatch.setattr(sor, "_madvise_populate_write", spy_madvise)
    monkeypatch.setattr(sor, "_fallback_populate_write", spy_fallback)

    page = 2 << 20
    buf = alloc_host_buffer(page, page)

    assert buf.nbytes == page
    assert madvise_calls == [(0, mmap.PAGESIZE), (0, page)]
    assert fallback_calls == []


def test_hugepage_buffer_wraps_probe_errors(monkeypatch):
    """A non-EINVAL probe error keeps the Cannot populate RuntimeError.

    Only the probe-sized range fails, so this distinguishes the probe from the
    full-range call: without the shared try/except the raw OSError would leak.
    """
    _real_mmap_without_hugetlb(monkeypatch)
    calls: list[tuple[int, int]] = []

    def probe_failure(mm, off, ln):
        calls.append((off, ln))
        if ln == mmap.PAGESIZE:
            raise OSError(errno.ENOMEM, "simulated probe failure")

    monkeypatch.setattr(sor, "_madvise_populate_write", probe_failure)

    page = 2 << 20
    with pytest.raises(
        RuntimeError, match="Cannot populate .* HugeTLB pages"
    ) as excinfo:
        alloc_host_buffer(page, page)
    assert isinstance(excinfo.value.__cause__, OSError)
    assert excinfo.value.__cause__.errno == errno.ENOMEM
    assert calls == [(0, mmap.PAGESIZE)]
