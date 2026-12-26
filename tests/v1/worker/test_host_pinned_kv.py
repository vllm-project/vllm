# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host mapping behind CacheConfig.kv_cache_host_pinned (no GPU needed)."""

import gc
import mmap

import pytest

from vllm.v1.worker.gpu.host_pinned_kv import _map_host_memory


def _smaps_field(addr: int, field: str) -> str:
    """`field` of the /proc/self/smaps mapping that holds `addr`."""
    inside = False
    with open("/proc/self/smaps") as f:
        lines = f.readlines()
    for line in lines:
        head = line.split()[0]
        if "-" in head and ":" not in head:
            lo, hi = (int(x, 16) for x in head.split("-"))
            inside = lo <= addr < hi
        elif inside and head == f"{field}:":
            return line.split()[1]
    raise AssertionError("mapping not found")


def test_mapping_is_thp_eligible_without_env(monkeypatch):
    try:
        with open("/sys/kernel/mm/transparent_hugepage/enabled") as f:
            mode = f.read()
    except OSError:
        pytest.skip("no THP")
    if "[madvise]" not in mode:
        pytest.skip("THP eligibility only follows MADV_HUGEPAGE in madvise mode")
    # Unlike the CPU offload buffer, THP does not depend on THP_MEM_ALLOC_ENABLE.
    monkeypatch.setenv("THP_MEM_ALLOC_ENABLE", "0")
    _, host = _map_host_memory(4 << 20)
    assert _smaps_field(host.data_ptr(), "THPeligible") == "1"


def test_mapping_is_whole_pages_and_zeroed():
    nbytes = mmap.PAGESIZE + 3
    _, host = _map_host_memory(nbytes)
    assert host.numel() == 2 * mmap.PAGESIZE
    assert int(host.abs().sum()) == 0


def test_on_release_runs_once_while_still_mapped():
    calls = []

    def on_release(address):
        with open("/proc/self/maps") as f:
            mapped = any(
                int(lo, 16) <= address < int(hi, 16)
                for lo, hi in (line.split()[0].split("-") for line in f)
            )
        calls.append((address, mapped))

    buf, host = _map_host_memory(mmap.PAGESIZE)
    address = host.data_ptr()
    buf.on_release = lambda: on_release(address)
    del buf
    view = host[:8]
    del host
    assert calls == []  # the view still holds the mapping
    del view
    gc.collect()
    assert calls == [(address, True)]
