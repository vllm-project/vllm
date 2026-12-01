# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
import mmap
import sys

import pytest

from tests.utils import core_dumped_bytes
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


def _thp_eligible(addr: int) -> bool:
    """THPeligible of the /proc/self/smaps mapping that holds `addr`."""
    inside = False
    with open("/proc/self/smaps") as f:
        lines = f.readlines()
    for line in lines:
        head = line.split()[0]
        if "-" in head and ":" not in head:
            lo, hi = (int(x, 16) for x in head.split("-"))
            inside = lo <= addr < hi
        elif inside and head == "THPeligible:":
            return line.split()[1] == "1"
    raise AssertionError("mapping not found")


@pytest.mark.parametrize("thp", [False, True])
def test_transparent_hugepages_is_explicit(thp, monkeypatch):
    try:
        with open("/sys/kernel/mm/transparent_hugepage/enabled") as f:
            mode = f.read()
    except OSError:
        pytest.skip("no THP")
    if "[madvise]" not in mode:
        pytest.skip("THP eligibility only follows MADV_HUGEPAGE in madvise mode")
    monkeypatch.setenv("THP_MEM_ALLOC_ENABLE", "0" if thp else "1")
    buf = alloc_host_buffer(4 << 20, transparent_hugepages=thp)
    assert _thp_eligible(buf.data_ptr()) == thp


def test_on_release_runs_once_while_still_mapped():
    calls = []

    def on_release(address):
        with open("/proc/self/maps") as f:
            mapped = any(
                int(lo, 16) <= address < int(hi, 16)
                for lo, hi in (line.split()[0].split("-") for line in f)
            )
        calls.append((address, mapped))

    buf = alloc_host_buffer(mmap.PAGESIZE, on_release=on_release)
    address = buf.data_ptr()
    view = buf[:8]
    del buf
    assert calls == []  # the view still holds the mapping
    del view
    gc.collect()
    assert calls == [(address, True)]
