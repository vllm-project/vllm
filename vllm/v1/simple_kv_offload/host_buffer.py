# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One host mapping backing a rank's CPU KV caches."""

import functools
import mmap
import os
from collections.abc import Callable

import torch

from vllm.logger import init_logger
from vllm.utils.host_memory import exclude_from_core_dump
from vllm.utils.math_utils import round_up
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    _get_populate_write_fn,
    _madvise_populate_write,
)

logger = init_logger(__name__)

HUGEPAGE_SIZES = {"2MB": 2 << 20, "1GB": 1 << 30}

_MAP_HUGETLB = 0x40000
_MAP_HUGE_SHIFT = 26


def parse_hugepage_size(value: object) -> int | None:
    """Parse `cpu_hugepage_block_size`; `None` or `"none"` disables it."""
    key = str(value or "none").upper()
    if key == "NONE":
        return None
    if key not in HUGEPAGE_SIZES:
        raise ValueError(
            f"Unsupported cpu_hugepage_block_size {value!r}; "
            f"expected one of {sorted(HUGEPAGE_SIZES)} or none"
        )
    return HUGEPAGE_SIZES[key]


class _ReleasingMmap(mmap.mmap):
    """Runs `on_release` while still mapped, right before unmapping."""

    on_release: Callable[[], None] | None = None

    def __del__(self) -> None:
        if self.on_release is not None:
            self.on_release()


def alloc_host_buffer(
    nbytes: int,
    hugepage_size: int | None = None,
    transparent_hugepages: bool | None = None,
    on_release: Callable[[int], None] | None = None,
) -> torch.Tensor:
    """Map and populate an int8 CPU tensor of whole backing pages.

    HugeTLB pages never fall back to ordinary pages. Without HugeTLB,
    `transparent_hugepages` asks for THP (MADV_HUGEPAGE); None defers to
    THP_MEM_ALLOC_ENABLE=1. `on_release(address)` runs when the last reference
    goes away, before the mapping is unmapped (e.g. to unregister it).
    """
    page_size = hugepage_size or mmap.PAGESIZE
    nbytes = round_up(max(nbytes, 1), page_size)
    kind = f"{page_size >> 20} MiB HugeTLB" if hugepage_size else "ordinary"
    flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
    if hugepage_size:
        flags |= _MAP_HUGETLB | (hugepage_size.bit_length() - 1) << _MAP_HUGE_SHIFT
    mmap_cls = _ReleasingMmap if on_release is not None else mmap.mmap
    try:
        buf = mmap_cls(-1, nbytes, flags=flags)
    except OSError as e:
        raise RuntimeError(
            f"Cannot map {nbytes / 2**30:.2f} GiB of {kind} pages: {e}. "
            "Reserve the pages on the host and request them for the container."
        ) from e
    # Keep pinned pages out of fork() children.
    buf.madvise(mmap.MADV_DONTFORK)
    exclude_from_core_dump(buf)
    if transparent_hugepages is None:
        transparent_hugepages = os.environ.get("THP_MEM_ALLOC_ENABLE") == "1"
    if not hugepage_size and transparent_hugepages:
        try:
            buf.madvise(mmap.MADV_HUGEPAGE)
        except OSError as e:
            logger.warning("MADV_HUGEPAGE failed: %s", e)
    populate = _madvise_populate_write if hugepage_size else _get_populate_write_fn(buf)
    try:
        # A pool or cgroup shortfall fails here instead of as SIGBUS or an
        # OOM kill while serving.
        populate(buf, 0, nbytes)
    except OSError as e:
        raise RuntimeError(
            f"Cannot populate {nbytes / 2**30:.2f} GiB of {kind} pages: "
            f"{e}. The container's memory or hugetlb limit is too small."
        ) from e
    tensor = torch.frombuffer(buf, dtype=torch.int8)
    if on_release is not None:
        assert isinstance(buf, _ReleasingMmap)
        buf.on_release = functools.partial(on_release, tensor.data_ptr())
    return tensor
