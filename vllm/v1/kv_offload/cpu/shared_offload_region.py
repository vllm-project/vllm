# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import ctypes
import errno
import functools
import math
import mmap
import os
import shutil
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from ctypes import c_int, c_long, c_longlong, c_size_t, c_ulong, c_void_p
from typing import Any, Protocol

import numpy as np
import torch

from vllm.distributed.device_communicators.shm_broadcast import (
    SHM_PATH,
    check_shm_free_space,
)
from vllm.logger import init_logger
from vllm.utils.host_memory import exclude_from_core_dump
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.kv_offload.cpu.memory import HUGEPAGE_2MB, CPUOffloadMemoryConfig

logger = init_logger(__name__)


class HostRegistrar(Protocol):
    """Host-memory registration, as needed by the shared mmap region."""

    def register_host(self, ptr: int, num_bytes: int) -> bool: ...

    def unregister_host(self, ptr: int) -> None: ...


class _NoopRegistrar:
    """Default for regions that are never pinned through this API."""

    def register_host(self, ptr: int, num_bytes: int) -> bool:
        return False

    def unregister_host(self, ptr: int) -> None:
        return


_NOOP_REGISTRAR: HostRegistrar = _NoopRegistrar()

# MADV_POPULATE_WRITE was added in Linux 5.14 (value 23).
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
_MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", None)
_THP_PMD_SIZE_PATH = "/sys/kernel/mm/transparent_hugepage/hpage_pmd_size"
_SMAPS_PATH = "/proc/self/smaps"
_MAP_FIXED = 0x10
# Page-cache inserts are serialized per shm file, capping pre-faulting of one
# file near 10 GiB/s; smaller segments are not worth a file.
_MIN_SEGMENT_BYTES = 1 << 30
# Split the shared region into this many shm files so workers pre-fault them
# in parallel (page-cache inserts are serialized per file).
REGION_SEGMENTS = 32
_PR_SET_THP_DISABLE = 41
_PR_GET_THP_DISABLE = 42


def parse_use_thp(extra_config: dict[str, Any]) -> bool:
    """Return whether the CPU KV region should request transparent huge pages."""
    return CPUOffloadMemoryConfig.from_extra_config(extra_config).use_thp


@functools.cache
def _libc_prctl() -> Callable[..., int]:
    prctl_fn = ctypes.CDLL(None, use_errno=True).prctl
    prctl_fn.argtypes = [c_int, c_ulong, c_ulong, c_ulong, c_ulong]
    prctl_fn.restype = c_int
    return prctl_fn


def _is_process_thp_disabled() -> bool:
    return _libc_prctl()(_PR_GET_THP_DISABLE, 0, 0, 0, 0) == 1


def _clear_process_thp_disable() -> bool:
    """Re-enable THP when the process inherited PR_SET_THP_DISABLE.

    Return whether this call changed the flag.
    """
    if not _is_process_thp_disabled():
        return False
    prctl_fn = _libc_prctl()
    if prctl_fn(_PR_SET_THP_DISABLE, 0, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, "Failed to enable THP for the CPU offload region")
    return True


def _restore_process_thp_disable() -> None:
    """Restore PR_SET_THP_DISABLE after the last concurrent THP operation."""
    prctl_fn = _libc_prctl()
    if prctl_fn(_PR_SET_THP_DISABLE, 1, 0, 0, 0) != 0:
        logger.warning("Failed to restore PR_SET_THP_DISABLE after THP pre-faulting")


@functools.cache
def _thp_pmd_size() -> int:
    """Return the kernel THP PMD size, falling back to 2 MiB."""
    try:
        with open(_THP_PMD_SIZE_PATH, encoding="ascii") as f:
            size = int(f.read().strip())
    except (OSError, ValueError):
        return HUGEPAGE_2MB
    if size < mmap.PAGESIZE or size & (size - 1):
        return HUGEPAGE_2MB
    return size


def _smaps_thp_eligible(address: int, length: int) -> bool | None:
    """Whether any VMA overlapping the range reports THPeligible.

    Returns None when smaps is unavailable or has no overlapping THPeligible
    field, so callers can skip the warning on kernels that do not expose it.
    """
    if length <= 0:
        return None
    end = address + length
    in_range = False
    overlapped = False
    saw_thpeligible = False
    eligible = False
    try:
        with open(_SMAPS_PATH, encoding="ascii", errors="replace") as f:
            for line in f:
                if line and line[0] in "0123456789abcdefABCDEF":
                    start_text, sep, rest = line.partition("-")
                    if not sep:
                        continue
                    end_text, _, _ = rest.partition(" ")
                    try:
                        start = int(start_text, 16)
                        vma_end = int(end_text, 16)
                    except ValueError:
                        continue
                    in_range = start < end and vma_end > address
                    overlapped = overlapped or in_range
                elif in_range and line.startswith("THPeligible:"):
                    saw_thpeligible = True
                    value = line.partition(":")[2].strip()
                    if value.isdigit() and int(value) != 0:
                        eligible = True
    except OSError:
        return None
    if not overlapped or not saw_thpeligible:
        return None
    return eligible


_thp_lock = threading.Lock()
_thp_users = 0
_thp_restore = False


@contextlib.contextmanager
def _thp_scope() -> Iterator[None]:
    """Share the process flag across overlapping pre-faults without serializing I/O."""
    global _thp_users, _thp_restore
    with _thp_lock:
        if not _thp_users:
            _thp_restore = _clear_process_thp_disable()
        _thp_users += 1
    try:
        yield
    finally:
        with _thp_lock:
            _thp_users -= 1
            if not _thp_users and _thp_restore:
                _restore_process_thp_disable()


def _enable_thp(mmap_obj: mmap.mmap, total_size: int, offset: int = 0) -> None:
    """Request THP for the PMD-aligned interior of a shared mmap."""
    madvise_hugepage = _MADV_HUGEPAGE
    assert madvise_hugepage is not None
    alignment = _thp_pmd_size()
    length = (total_size // alignment) * alignment
    if length <= 0:
        logger.warning(
            "CPU KV offload region is smaller than the %d-byte THP PMD size; "
            "THP is not applicable",
            alignment,
        )
        return
    address = ctypes.addressof(ctypes.c_char.from_buffer(mmap_obj)) + offset
    with _thp_scope():
        try:
            mmap_obj.madvise(madvise_hugepage, offset, length)
        except OSError as e:
            raise RuntimeError(
                "Could not request transparent huge pages for the CPU KV offload "
                "region. Ensure the host kernel supports THP and that THP is "
                "enabled for this process."
            ) from e
        if _smaps_thp_eligible(address, length) is False:
            logger.warning(
                "MADV_HUGEPAGE succeeded for the CPU KV offload region, but the "
                "mapping is not THP-eligible (THPeligible: 0) and will stay on "
                "base pages. Ensure THP is enabled and that the tmpfs mount "
                "backing the region (usually /dev/shm) allows huge pages."
            )
    logger.info(
        "Requested THP for CPU KV offload region: base=%#x range=[%d, %d) (%.2f GiB)",
        address,
        0,
        length,
        length / (1 << 30),
    )


def _wait_for_file_size(fd: int, expected_size: int, timeout: float = 30.0) -> None:
    """Spin-wait until the file reaches expected_size (creator truncated it)."""
    deadline = time.monotonic() + timeout
    while True:
        if os.fstat(fd).st_size >= expected_size:
            return
        if os.fstat(fd).st_nlink == 0:
            raise RuntimeError(
                "Shared offload region creator failed during initialization."
            )
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"Timed out waiting for mmap file to reach {expected_size} bytes"
            )
        time.sleep(0.005)


@functools.cache
def _libc_mmap() -> Callable[..., int | None]:
    mmap_fn = ctypes.CDLL(None, use_errno=True).mmap
    mmap_fn.argtypes = [c_void_p, c_size_t, c_int, c_int, c_int, c_long]
    mmap_fn.restype = c_void_p
    return mmap_fn


def _madvise_populate_write(mmap_obj: mmap.mmap, offset: int, length: int) -> None:
    try:
        mmap_obj.madvise(_MADV_POPULATE_WRITE, offset, length)
    except OSError as e:
        # A full tmpfs makes MADV_POPULATE_WRITE fail with EFAULT ("Bad
        # address"), which does not point at the cause. The error stays an
        # OSError so callers' own handlers still apply (not every mapping is
        # in /dev/shm). Every other errno is re-raised unchanged; EINVAL
        # selects the per-page fallback.
        if e.errno != errno.EFAULT:
            raise
        space = ""
        with contextlib.suppress(OSError):
            if os.path.isdir(SHM_PATH):
                usage = shutil.disk_usage(SHM_PATH)
                space = (
                    f" (now {usage.free / (1 << 30):.2f} GiB free of "
                    f"{usage.total / (1 << 30):.2f} GiB)"
                )
        raise OSError(
            errno.EFAULT,
            "Pre-faulting the mapping failed with EFAULT, most likely because "
            f"the memory backing it ran out. If it is in {SHM_PATH}{space}, "
            f"note that {SHM_PATH} is shared by every process that uses it, "
            "including other data-parallel engines; increase its capacity or "
            "reduce the host buffer size",
        ) from e


def _fallback_populate_write(mmap_obj: mmap.mmap, offset: int, length: int) -> None:
    # Touch one byte per page via a read-modify-write so existing bytes are
    # preserved — a peer worker may have already written KV data into this
    # shared mmap by the time we run on a kernel without MADV_POPULATE_WRITE.
    arr = np.frombuffer(mmap_obj, dtype=np.uint8)
    arr[offset : offset + length : mmap.PAGESIZE] |= 0


def _get_populate_write_fn(
    mmap_obj: mmap.mmap,
) -> Callable[[mmap.mmap, int, int], None]:
    """Select the pre-faulting method once for this mmap."""
    try:
        _madvise_populate_write(mmap_obj, 0, mmap.PAGESIZE)
    except OSError as e:
        if e.errno != errno.EINVAL:
            raise
        logger.warning(
            "MADV_POPULATE_WRITE is not supported; falling back to per-page "
            "writes for mmap pre-population. Startup may be slower."
        )
        return _fallback_populate_write
    return _madvise_populate_write


@functools.cache
def _libc_madvise() -> Callable[[int, int, int], int]:
    # Called through ctypes, so the GIL is released while pages fault in.
    madvise_fn = ctypes.CDLL(None, use_errno=True).madvise
    madvise_fn.argtypes = [c_void_p, c_size_t, c_int]
    madvise_fn.restype = c_int
    return madvise_fn


def _layer_major_slabs_end(
    start_offset: int,
    num_chunks: int,
    tensor_page_sizes: Sequence[int],
    page_size: int = mmap.PAGESIZE,
) -> int:
    """Exclusive end byte offset for one worker's layer-major slabs with each
    slab aligned to `gcd(page_size, tensor_page_size)` so interior page-aligned
    cuts exist."""
    offset = start_offset
    for tensor_page_size in tensor_page_sizes:
        if tensor_page_size > 0:
            offset = (
                round_up(offset, math.gcd(page_size, tensor_page_size))
                + num_chunks * tensor_page_size
            )
    return offset


def _layer_major_worker_area_end(
    num_chunks: int,
    row_stride: int,
    cpu_page_size: int,
    rank: int,
    *,
    private: bool,
) -> int:
    """Exclusive byte bound for `rank`'s slabs in a layer-major region."""
    if private or (rank == 0 and row_stride < 2 * cpu_page_size):
        return num_chunks * row_stride
    return (rank + 1) * num_chunks * cpu_page_size


def _layer_major_fits_region(
    num_chunks: int,
    row_stride: int,
    cpu_page_size: int,
    rank: int,
    tensor_page_sizes: Sequence[int] | None,
    page_size: int,
    *,
    private: bool,
) -> bool:
    """Return True if aligned layer-major slabs fit safely without cross-rank
    layout divergence.

    In a multi-slot shared region (`not private` with room for multiple ranks),
    peers cannot verify one another's `tensor_page_sizes` locally (or whether a
    peer passed them at all), so every rank falls back to chunk-major together.
    """
    if not (private or (rank == 0 and row_stride < 2 * cpu_page_size)):
        return False
    total_size = num_chunks * row_stride
    worker_start = rank * num_chunks * cpu_page_size
    worker_end = _layer_major_worker_area_end(
        num_chunks, row_stride, cpu_page_size, rank, private=private
    )
    if worker_end > total_size:
        return False
    if tensor_page_sizes is None:
        return True
    return (
        _layer_major_slabs_end(worker_start, num_chunks, tensor_page_sizes, page_size)
        <= worker_end
    )


def _find_layer_major_pin_cut(
    pos: int,
    target: int,
    end: int,
    page_size: int,
    slabs: list[tuple[int, int, int]],
) -> int:
    """Return a page-aligned cut in (pos, end] that does not split any block
    of any layer-major tensor slab.

    Prefers the largest safe cut <= target; if none exists in (pos, target],
    advances to the first safe cut > pos (at most end).
    """
    # Search earlier slabs before allowing a registration to exceed its limit.
    for backward in (True, False):
        cut = target
        for start, stop, block_bytes in reversed(slabs) if backward else slabs:
            if not start < cut < stop:
                continue
            g = math.gcd(page_size, block_bytes)
            if start % g == 0:
                # Aligned block boundaries repeat every lcm(page, block) bytes.
                step = math.lcm(page_size, block_bytes)
                mod = page_size // g
                k = (-(start // g) * pow(block_bytes // g, -1, mod)) % mod
                first = start + k * block_bytes
                candidate = (
                    cut - (cut - first) % step
                    if backward
                    else cut + (first - cut) % step
                )
                if start <= candidate <= stop:
                    cut = candidate
                    break
            # Rounding out of this slab may place the cut inside its neighbor.
            cut = start - start % page_size if backward else round_up(stop, page_size)
        if cut > pos:
            return min(cut, end)
    return end

def _hugetlbfs_allocation_error(length: int) -> RuntimeError:
    return RuntimeError(
        f"Could not allocate {length} bytes for the CPU KV offload "
        "region from HugeTLB pages. Reserve enough hugepages on the "
        "host and allow them in the container."
    )


def _raise_hugetlbfs_fault(err: int, length: int, *, operation: str = "madvise") -> None:
    if err == errno.EINVAL:
        if operation == "fallocate":
            raise RuntimeError("hugetlbfs fallocate failed with EINVAL")
        raise RuntimeError(
            "hugetlbfs requires MADV_POPULATE_WRITE for safe pre-faulting"
        )
    if err in (errno.EFAULT, errno.ENOMEM, errno.ENOSPC):
        raise _hugetlbfs_allocation_error(length)
    if err in (errno.EOPNOTSUPP, errno.ENOSYS):
        raise RuntimeError("hugetlbfs fallocate is not supported by this kernel")
    raise OSError(err, os.strerror(err))


@functools.cache
def _libc_fallocate() -> Callable[[int, int, int, int], int]:
    fallocate_fn = ctypes.CDLL(None, use_errno=True).fallocate
    fallocate_fn.argtypes = [c_int, c_int, c_longlong, c_longlong]
    fallocate_fn.restype = c_int
    return fallocate_fn


def _fallocate_hugetlbfs(fd: int, offset: int, length: int, hugepage_size: int) -> None:
    """Preallocate whole hugetlb pages for a file range via fallocate()."""
    start = offset - offset % hugepage_size
    end = round_up(offset + length, hugepage_size)
    alloc_length = end - start
    if alloc_length <= 0:
        return
    while True:
        if _libc_fallocate()(fd, 0, start, alloc_length) == 0:
            return
        err = ctypes.get_errno()
        if err == errno.EINTR:
            continue
        _raise_hugetlbfs_fault(err, alloc_length, operation="fallocate")


def _populate_hugetlbfs(
    mapping: mmap.mmap,
    offset: int,
    length: int,
    *,
    fd: int | None = None,
    hugepage_size: int = HUGEPAGE_2MB,
) -> None:
    # A per-page write can terminate the process with SIGBUS on exhaustion.
    try:
        mapping.madvise(_MADV_POPULATE_WRITE, offset, length)
    except OSError as exc:
        if exc.errno == errno.EINVAL and fd is not None:
            _fallocate_hugetlbfs(fd, offset, length, hugepage_size)
            return
        _raise_hugetlbfs_fault(exc.errno, length)


def _truncate_file(fd: int, length: int, *, use_hugetlbfs: bool) -> None:
    try:
        os.ftruncate(fd, length)
    except OSError as e:
        if use_hugetlbfs:
            raise _hugetlbfs_allocation_error(length) from e
        raise


class SharedOffloadRegion:
    """Single mmap-backed memory region shared across all workers for a
    vLLM instance.  Workers coordinate via the filesystem: the first worker
    to open the file with O_EXCL becomes the creator and calls ftruncate;
    the rest open the existing file and wait until it reaches the expected
    size.  Each worker then mmap()s the full file.

    File path: `mmap_path` if given, and `engine_id` is then unused;
    otherwise /dev/shm/vllm_offload_{engine_id}.mmap.  Further segment files
    add a `.{i}` suffix.  When a barrier is given, the path is unlinked once
    every worker has mapped the file, so the kernel reclaims the memory when
    the last worker exits, no matter how it exits; mappings taken before the
    unlink stay valid.

    Regions opened at the same `mmap_path` share its files.  The caller owns
    files at a custom path: pass no barrier to keep them for later openers.

    `populate_shard=(index, count)` pre-faults only this worker's contiguous
    share, for layouts where every worker maps the same bytes. The barrier
    also waits for all shards to finish pre-faulting before returning.
    `num_segments` splits backing files beneath the contiguous mapping.
    `populate=False` skips pre-faulting, for a mapper whose peers pre-fault
    every page or that calls prefault() later.

    `private=True` declares that no peer maps this file: it takes no barrier
    or shard population, and its unlink owner removes the path after mapping.
    `join_only=True` refuses to create the file. The opener must find one
    that workers already mapped.
    """

    BLOCK_SIZE_ALIGNMENT: int = mmap.PAGESIZE
    layer_major: bool = False

    def __init__(
        self,
        engine_id: str,
        num_chunks: int,
        rank: int | None,
        kv_bytes_per_chunk: int,
        cpu_page_size: int,
        barrier: Callable[[], None] | None = None,
        *,
        creator_memory_check: Callable[[int], None] | None = None,
        populate_shard: tuple[int, int] | None = None,
        num_segments: int = 1,
        unlink_owner: bool,
        join_only: bool = False,
        private: bool = False,
        populate: bool = True,
        mmap_path: str | None = None,
        memory_config: CPUOffloadMemoryConfig | None = None,
        registrar: HostRegistrar | None = None,
        layer_major: bool = False,
        tensor_page_sizes: Sequence[int] | None = None,
    ) -> None:
        assert not private or (
            unlink_owner and barrier is None and populate_shard is None
        )
        assert not (private and join_only)
        memory_config = memory_config or CPUOffloadMemoryConfig()
        use_thp = memory_config.use_thp
        use_hugetlbfs = memory_config.use_hugetlbfs
        hugepage_size = memory_config.hugepage_size
        self.page_size = mmap.PAGESIZE
        assert kv_bytes_per_chunk % self.page_size == 0
        # The runtime that registered pinned ranges is also the one that
        # unregisters them, so cleanup cannot cross platform APIs.
        self._registrar = registrar or _NOOP_REGISTRAR

        self.num_chunks = num_chunks
        self._row_stride = kv_bytes_per_chunk
        self.total_size_bytes = self.num_chunks * self._row_stride
        self.cpu_page_size = cpu_page_size
        self.use_thp = use_thp
        self.use_hugetlbfs = use_hugetlbfs
        self.hugepage_size = hugepage_size
        self._mmap_offset = 0
        # HugeTLB files must be sized to whole hugepages. Keep the logical
        # capacity unchanged and map the rounded-up backing size.
        self.mapped_size_bytes = memory_config.mapped_size(self.total_size_bytes)
        # Only explicit paths are caller-owned, including in relocated directories.
        self.mmap_path = mmap_path or memory_config.mmap_path(engine_id)
        if use_hugetlbfs:
            # HugeTLB pages are pre-reserved and a MAP_FIXED mapping must be
            # hugepage-aligned; keep the hugetlbfs path to one file/mapping.
            num_segments = 1
            alignment = hugepage_size
        else:
            num_segments = min(
                num_segments, self.total_size_bytes // _MIN_SEGMENT_BYTES
            )
            if use_thp:
                # Each segment file is mapped from its own offset 0. Align every
                # segment boundary so that each file starts on a PMD boundary
                # within the aligned reservation.
                alignment = _thp_pmd_size()
            else:
                alignment = HUGEPAGE_2MB if num_chunks == 1 else self._row_stride
        segment_bytes = round_up(
            cdiv(self.mapped_size_bytes, max(1, num_segments)), alignment
        )
        # (path, offset, length) per file.
        self._segments = [
            (
                f"{self.mmap_path}.{i}" if i else self.mmap_path,
                offset,
                min(segment_bytes, self.mapped_size_bytes - offset),
            )
            for i, offset in enumerate(range(0, self.mapped_size_bytes, segment_bytes))
        ]
        self._mmap_identities: dict[str, tuple[int, int]] = {}
        self.rank = rank
        self.fd: int | None = None
        self.mmap_obj: mmap.mmap | None = None
        self._mmap_view: memoryview | None = None
        self._base: torch.Tensor | None = None
        self._views: list[torch.Tensor] = []
        self.is_pinned = False
        self.pinned_addresses: list[int] = []
        if rank is not None:
            if layer_major:
                # Worker owns one contiguous slab holding all tensor slabs:
                # [tensor0 (num_chunks * t0_size) | tensor1 (...) | ...]
                worker_bytes = self.num_chunks * cpu_page_size
                worker_start = rank * worker_bytes
                worker_area_end = _layer_major_worker_area_end(
                    self.num_chunks,
                    self._row_stride,
                    cpu_page_size,
                    rank,
                    private=private,
                )
                if not _layer_major_fits_region(
                    self.num_chunks,
                    self._row_stride,
                    cpu_page_size,
                    rank,
                    tensor_page_sizes,
                    self.page_size,
                    private=private,
                ):
                    logger.info(
                        "Falling back to chunk-major CPU offload layout: "
                        "layer-major slabs do not fit safely in this region"
                    )
                    layer_major = False
            self.layer_major = layer_major
            if self.layer_major:
                self._worker_offset = worker_start
                self._worker_area_end = worker_area_end
                assert self._worker_area_end <= self.total_size_bytes, (
                    f"Layer-major worker area end {self._worker_area_end} "
                    f"exceeds total region size {self.total_size_bytes}"
                )
            else:
                # byte offset to this worker's first slot within each chunk row
                self._worker_offset = rank * cpu_page_size
                # exclusive upper bound for this worker's area within each row
                self._worker_area_end = (rank + 1) * cpu_page_size
        else:
            self.layer_major = layer_major
        created_path = False
        barriers_remaining = 2 if populate_shard is not None else 1
        try:
            try:
                self.fd = os.open(
                    self.mmap_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600
                )
            except FileExistsError:
                # Joiner path — another worker won O_EXCL. Reopen and wait
                # for the file to reach expected size.
                self.fd = os.open(self.mmap_path, os.O_RDWR)
                _wait_for_file_size(self.fd, self._segments[0][2])
                if not mmap_path or unlink_owner:
                    for path, offset, _ in self._segments:
                        # Segment 0 is self.fd. stat(path) can name a file
                        # created after this open.
                        stat = os.fstat(self.fd) if offset == 0 else os.stat(path)
                        self._mmap_identities[path] = (stat.st_dev, stat.st_ino)
                logger.info("Opened existing mmap file %s", self.mmap_path)
            else:
                # Creator path. We won O_EXCL, so we own the file: any
                # failure here must clean up so concurrent joiners don't
                # land on a 0-byte stub and spin in _wait_for_file_size
                # for the full 30 s timeout.
                created_path = True
                stat = os.fstat(self.fd)
                self._mmap_identities[self.mmap_path] = (stat.st_dev, stat.st_ino)
                if join_only:
                    raise RuntimeError(
                        f"{self.mmap_path} must already exist; "
                        "the scheduler only joins a region workers mapped"
                    )
                if not mmap_path:
                    # Reclaim orphaned engine files before checking capacity.
                    # Unlinking keeps any surviving workers' mappings intact.
                    for path, _, _ in self._segments[1:]:
                        with contextlib.suppress(FileNotFoundError):
                            os.unlink(path)
                if creator_memory_check is not None:
                    creator_memory_check(self.mapped_size_bytes)
                region_dir = os.path.dirname(os.path.abspath(self.mmap_path))
                if not use_hugetlbfs:
                    check_shm_free_space(
                        self.mapped_size_bytes,
                        shm_path=region_dir,
                        allocation_name=(
                            f"CPU KV offload shared region in {region_dir}"
                        ),
                    )
                for path, _, length in self._segments[1:]:
                    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                    try:
                        stat = os.fstat(fd)
                        self._mmap_identities[path] = (stat.st_dev, stat.st_ino)
                        _truncate_file(fd, length, use_hugetlbfs=use_hugetlbfs)
                    except Exception:
                        os.close(fd)
                        with contextlib.suppress(FileNotFoundError):
                            os.unlink(path)
                        raise
                    os.close(fd)
                # Joiners wait for the first file, so size it last.
                _truncate_file(
                    self.fd, self._segments[0][2], use_hugetlbfs=use_hugetlbfs
                )
                logger.info(
                    "Created mmap file %s (%.2f GB logical, %.2f GB mapped)",
                    self.mmap_path,
                    self.total_size_bytes / 1e9,
                    self.mapped_size_bytes / 1e9,
                )

            single = len(self._segments) == 1
            if use_thp:
                # Reserve an oversized mapping and map the segment files into
                # its PMD-aligned interior. This aligns both the reservation
                # base and each segment start for PMD mappings.
                thp_alignment = _thp_pmd_size()
                reservation = os.memfd_create("vllm_offload_reservation")
                try:
                    reservation_size = self.total_size_bytes + thp_alignment
                    os.ftruncate(reservation, reservation_size)
                    self.mmap_obj = mmap.mmap(
                        reservation,
                        reservation_size,
                        flags=mmap.MAP_SHARED,
                        prot=mmap.PROT_READ | mmap.PROT_WRITE,
                    )
                finally:
                    os.close(reservation)
                base = ctypes.addressof(ctypes.c_char.from_buffer(self.mmap_obj))
                self._mmap_offset = (-base) % thp_alignment
                self._map_segments()
            elif single:
                try:
                    self.mmap_obj = mmap.mmap(
                        self.fd,
                        self.mapped_size_bytes,
                        flags=mmap.MAP_SHARED,
                        prot=mmap.PROT_READ | mmap.PROT_WRITE,
                    )
                except OSError as e:
                    if use_hugetlbfs:
                        raise _hugetlbfs_allocation_error(self.mapped_size_bytes) from e
                    raise
            else:
                # Reserve one anonymous mapping and map the segment files into
                # it.
                reservation_size = self.mapped_size_bytes
                reservation = os.memfd_create("vllm_offload_reservation")
                try:
                    os.ftruncate(reservation, reservation_size)
                    self.mmap_obj = mmap.mmap(
                        reservation,
                        reservation_size,
                        flags=mmap.MAP_SHARED,
                        prot=mmap.PROT_READ | mmap.PROT_WRITE,
                    )
                finally:
                    os.close(reservation)
                self._map_segments()
            exclude_from_core_dump(self.mmap_obj)
            if use_thp:
                _enable_thp(self.mmap_obj, self.total_size_bytes, self._mmap_offset)
            if barrier is not None:
                barriers_remaining -= 1
                barrier()
            if populate_shard is not None:
                if unlink_owner:
                    self._unlink()
                with _thp_scope() if use_thp else contextlib.nullcontext():
                    populate_write_fn = self._population_method()
                    index, count = populate_shard
                    share = round_up(cdiv(self.total_size_bytes, count), self.page_size)
                    start = min(index * share, self.total_size_bytes)
                    if start < self.total_size_bytes:
                        length = min(share, self.total_size_bytes - start)
                        populate_write_fn(
                            self.mmap_obj, self._mmap_offset + start, length
                        )
                if barrier is not None:
                    barriers_remaining -= 1
                    barrier()
            elif unlink_owner:
                self._unlink()
        except Exception:
            path_unlinked = False
            if created_path:
                self._unlink_for_abort()
                path_unlinked = True
            self._cleanup_local_resources()
            # Join remaining barriers so peers do not wait until the collective
            # times out. A barrier failure must not replace the setup error.
            if barrier is not None:
                for _ in range(barriers_remaining):
                    try:
                        barrier()
                    except Exception:
                        logger.warning(
                            "Failed to release peers waiting at the mmap barrier",
                            exc_info=True,
                        )
            if not path_unlinked:
                self._unlink_for_abort()
            raise

        self._created_for_peers = created_path and not mmap_path and not unlink_owner
        try:
            self._mmap_view = memoryview(self.mmap_obj)[
                self._mmap_offset : self._mmap_offset + self.total_size_bytes
            ]
            self._base = torch.frombuffer(self._mmap_view, dtype=torch.int8)
            self._views = []
            self.is_pinned = False
            self.pinned_addresses = []

            if populate_shard is not None or not populate:
                return
            with _thp_scope() if use_thp else contextlib.nullcontext():
                self._initialize_buffer(rank, cpu_page_size)
        except Exception:
            self._views.clear()
            self._base = None
            if self._mmap_view is not None:
                self._mmap_view.release()
                self._mmap_view = None
            self.abort_startup_cleanup()
            raise

    def _population_method(self) -> Callable[[mmap.mmap, int, int], None]:
        assert self.mmap_obj is not None
        if self.use_hugetlbfs:
            assert self.fd is not None
            return functools.partial(
                _populate_hugetlbfs,
                fd=self.fd,
                hugepage_size=self.hugepage_size,
            )
        return _get_populate_write_fn(self.mmap_obj)

    def _initialize_buffer(self, rank: int | None, cpu_page_size: int) -> None:
        assert self.mmap_obj is not None
        populate_write_fn = self._population_method()

        map_offset = self._mmap_offset
        if rank is not None:
            _t0 = time.perf_counter()
            for offset, length in self.iter_worker_slot_ranges():
                populate_write_fn(self.mmap_obj, map_offset + offset, length)
            logger.debug(
                "MADV_POPULATE_WRITE loop: %d chunks in %.3f s",
                self.num_chunks,
                time.perf_counter() - _t0,
            )
        else:
            _t0 = time.perf_counter()
            populate_write_fn(self.mmap_obj, map_offset, self.total_size_bytes)
            logger.debug(
                "MADV_POPULATE_WRITE entire region: %.3f s",
                time.perf_counter() - _t0,
            )

    def _map_segments(self) -> None:
        """Replace the anonymous mapping with the segment files, back to back."""
        assert self.mmap_obj is not None and self.fd is not None
        base = (
            ctypes.addressof(ctypes.c_char.from_buffer(self.mmap_obj))
            + self._mmap_offset
        )
        for path, offset, length in self._segments:
            fd = self.fd if offset == 0 else os.open(path, os.O_RDWR)
            try:
                address = _libc_mmap()(
                    base + offset,
                    length,
                    mmap.PROT_READ | mmap.PROT_WRITE,
                    mmap.MAP_SHARED | _MAP_FIXED,
                    fd,
                    0,
                )
                if address != base + offset:
                    raise OSError(ctypes.get_errno(), f"Failed to map {path}")
            finally:
                if fd != self.fd:
                    os.close(fd)

    def _unlink(self) -> None:
        """Unlink only segment paths that still name this generation."""
        for path, _, _ in self._segments:
            identity = self._mmap_identities.get(path)
            if identity is None:
                continue
            with contextlib.suppress(FileNotFoundError):
                stat = os.stat(path)
                if (stat.st_dev, stat.st_ino) == identity:
                    os.unlink(path)
                    logger.info("Unlinked mmap file %s", path)
                else:
                    logger.warning(
                        "Kept mmap file %s: it no longer names our region", path
                    )

    def prefault_ranges(
        self, shard: tuple[int, int] | None = None
    ) -> list[tuple[int, int]]:
        """Ranges a deferred pre-fault covers: this rank's slots, or the whole
        region, which `shard=(index, count)` walks from that share onwards."""
        if shard is not None:
            # Workers that share every byte each pin the whole region, so each
            # maps all of it first: a page pinned before it is mapped is faulted
            # inside the registration call. Starting on its own share spreads
            # the first allocation of the pages across the files.
            index, count = shard
            share = round_up(cdiv(self.total_size_bytes, count), self.page_size)
            start = min(index * share, self.total_size_bytes)
            return [(start, self.total_size_bytes - start), (0, start)]
        if self.rank is not None:
            return list(self.iter_worker_slot_ranges())
        return [(0, self.total_size_bytes)]

    def prefault(self, offset: int, length: int) -> None:
        """Pre-fault a range without holding the GIL."""
        with _thp_scope() if self.use_thp else contextlib.nullcontext():
            addr = self.base_tensor.data_ptr() + offset
            if _libc_madvise()(addr, length, _MADV_POPULATE_WRITE) == 0:
                return
            err = ctypes.get_errno()
            if self.use_hugetlbfs:
                if err == errno.EINVAL and self.fd is not None:
                    _fallocate_hugetlbfs(
                        self.fd,
                        self._mmap_offset + offset,
                        length,
                        self.hugepage_size,
                    )
                    return
                _raise_hugetlbfs_fault(err, length)
            if err != errno.EINVAL:
                raise OSError(err, os.strerror(err))
            assert self.mmap_obj is not None
            _fallback_populate_write(self.mmap_obj, self._mmap_offset + offset, length)

    def iter_worker_slot_ranges(self) -> Iterator[tuple[int, int]]:
        """Yield this worker's slots as page-aligned (offset, length) ranges."""
        assert self.rank is not None
        if self.layer_major:
            worker_bytes = self.num_chunks * self.cpu_page_size
            if worker_bytes == 0:
                return
            start = self.rank * worker_bytes
            aligned = start - start % self.page_size
            used_end = max(start + worker_bytes, self._worker_offset)
            end = round_up(used_end, self.page_size)
            yield aligned, end - aligned
            return
        worker_offset = self.rank * self.cpu_page_size
        first = 0
        if len(self._segments) > 1:
            # Start each worker on a different file.
            first = (
                self.rank * self.num_chunks // (self._row_stride // self.cpu_page_size)
            )
        for i in range(self.num_chunks):
            row = (first + i) % self.num_chunks
            start = row * self._row_stride + worker_offset
            aligned = start - start % self.page_size
            end = round_up(start + self.cpu_page_size, self.page_size)
            yield aligned, end - aligned

    def iter_layer_major_pin_ranges(
        self,
        max_chunk_bytes: int,
        *,
        worker_slot_only: bool,
    ) -> Iterator[tuple[int, int]]:
        """Yield page-aligned (offset, length) ranges of at most
        `max_chunk_bytes` (unless a block-safe boundary lies further) so no
        single tensor block straddles two host-memory registrations."""
        assert self.layer_major
        chunk_limit = max(max_chunk_bytes // self.page_size, 1) * self.page_size
        slabs = sorted(
            (
                v.storage_offset(),
                v.storage_offset() + v.shape[0] * v.shape[1],
                v.shape[1],
            )
            for v in self._views
            if v.shape[0] > 0 and v.shape[1] > 0
        )
        base_ranges: Iterator[tuple[int, int]] | tuple[tuple[int, int], ...] = (
            self.iter_worker_slot_ranges()
            if worker_slot_only
            else ((0, self.total_size_bytes),)
        )
        for start, length in base_ranges:
            end = start + length
            pos = start
            while pos < end:
                if end - pos <= chunk_limit:
                    yield pos, end - pos
                    break
                target = pos + chunk_limit
                cut = (
                    _find_layer_major_pin_cut(pos, target, end, self.page_size, slabs)
                    if slabs
                    else target
                )
                yield pos, cut - pos
                pos = cut

    @property
    def registrar(self) -> HostRegistrar:
        return self._registrar

    @property
    def row_stride(self) -> int:
        return self._row_stride

    @property
    def base_tensor(self) -> torch.Tensor:
        if self._base is None:
            raise RuntimeError("Shared offload region has been released.")
        return self._base

    def create_next_worker_view(
        self, tensor_page_size: int, *, offset: int | None = None
    ) -> torch.Tensor:
        """Allocate a strided int8 view for this worker, one canonical tensor.

        Must be called once per canonical tensor.

        In chunk-major layout (`layer_major=False`), the full mmap layout is:

            worker0_chunk0 | worker1_chunk0 | ... | worker{M-1}_chunk0
            worker0_chunk1 | worker1_chunk1 | ... | worker{M-1}_chunk1
            ...

        Each worker_chunk cell is cpu_page_size bytes and holds all canonical
        tensors for that worker and chunk concatenated. Returns shape
        (num_chunks, tensor_page_size) with stride (row_stride, 1).
        Direct FS files (fs/worker.py) use the same cell layout.

        In layer-major layout (`layer_major=True`), each worker owns one
        contiguous slab and each tensor occupies a contiguous sub-slab of
        `num_chunks * tensor_page_size` bytes. Returns shape
        (num_chunks, tensor_page_size) with stride (tensor_page_size, 1),
        enabling contiguous multi-chunk transfers per layer.

        Using int8 keeps stride == bytes, so swap_blocks address arithmetic
        works without any dtype conversion.

        Args:
            tensor_page_size: Bytes per chunk for this tensor.
            offset: Start a group at this byte offset within the worker's slot.

        """
        assert self.rank is not None
        if self.layer_major:
            assert offset is None
            align = (
                math.gcd(self.page_size, tensor_page_size)
                if tensor_page_size > 0
                else 1
            )
            start_offset = round_up(self._worker_offset, align)
            advance = self.num_chunks * tensor_page_size
        else:
            if offset is None:
                start_offset = self._worker_offset
            else:
                assert 0 <= offset <= self.cpu_page_size
                start_offset = self.rank * self.cpu_page_size + offset
            advance = tensor_page_size
        new_offset = start_offset + advance
        assert new_offset <= self._worker_area_end, (
            f"Worker offset {new_offset} exceeds worker area end "
            f"{self._worker_area_end} (overflowed by "
            f"{new_offset - self._worker_area_end} bytes)"
        )
        row_stride = tensor_page_size if self.layer_major else self._row_stride
        worker_layer_view = torch.as_strided(
            self._base,
            size=(self.num_chunks, tensor_page_size),
            stride=(row_stride, 1),
            storage_offset=start_offset,
        )
        self._worker_offset = new_offset
        self._views.append(worker_layer_view)
        return worker_layer_view

    def create_canonical_view(self, offset: int, tensor_page_size: int) -> torch.Tensor:
        """Allocate a strided int8 view shared by all workers at an explicit
        byte offset within each chunk row (canonical layout).

        Must be called instead of `create_next_worker_view`. The full mmap
        layout is:

            |<-------- canonical area ------->|<-------- unused ------->|
            |  all workers share this area    |                         |
            |                                 |                         |
            | [ canonical_t0 | canonical_t1 ] |                         |
            | [ canonical_t0 | canonical_t1 ] |                         |
            | [ canonical_t0 | canonical_t1 ] |                         |

        Each `canonical_t{i}` cell is that tensor's canonical page for the
        chunk; consecutive rows are separated by `row_stride`. Every worker
        gets the identical byte ranges and writes only its disjoint bytes
        within them, as described by its canonical mappings, unlike
        `create_next_worker_view`, which gives each worker a private
        `cpu_page_size` slot per row.

        The trailing unused bytes exist only when the canonical pages sum to
        less than `row_stride`: page-alignment padding of the row, or
        deduplication of KV replicated across workers (e.g. the MLA latent),
        where one canonical copy replaces `world_size` worker copies.

        Args:
            offset: Byte offset within each chunk row where this tensor starts.
            tensor_page_size: Canonical bytes per chunk for this tensor.

        """
        if self.layer_major:
            raise ValueError(
                "create_canonical_view() requires chunk-major layout "
                "(layer_major=False)"
            )
        assert offset >= 0
        assert offset + tensor_page_size <= self._row_stride
        view = torch.as_strided(
            self._base,
            size=(self.num_chunks, tensor_page_size),
            stride=(self._row_stride, 1),
            storage_offset=offset,
        )
        self._views.append(view)
        return view

    def create_kv_memoryview(self) -> memoryview:
        """Return a zero-copy memoryview over the entire KV buffer.

        Shape: (num_chunks, row_stride_bytes). Secondary tiers address
        chunk *b* as `view[b]`.
        """
        if self.layer_major:
            raise ValueError(
                "create_kv_memoryview() requires chunk-major layout (layer_major=False)"
            )
        assert self._base is not None
        kv_tensor = self._base.view(self.num_chunks, self._row_stride)
        np_arr = kv_tensor.numpy()
        assert np_arr.ctypes.data == self._base.data_ptr(), (
            "view()/numpy() created a copy instead of sharing the mmap buffer; "
            "secondary tiers require zero-copy access to primary KV data"
        )
        return memoryview(np_arr)

    def _cleanup_local_resources(self) -> None:
        if self.is_pinned and self._base is not None:
            base_ptr = self._base.data_ptr()
            addresses = self.pinned_addresses or [base_ptr]
            for address in reversed(addresses):
                self._registrar.unregister_host(address)
            self.pinned_addresses.clear()
            self.is_pinned = False
        # Release views before _base: each view holds a _base reference and a
        # direct StorageImpl reference.  Freeing views first lets both refcounts
        # drop so the storage (which holds the mmap_obj buffer export) is freed
        # before mmap_obj.close() is called below.
        if self._views is not None:
            self._views.clear()
        self._base = None
        if self._mmap_view is not None:
            self._mmap_view = None
        if self.mmap_obj:
            retained = False
            try:
                self.mmap_obj.close()
            except BufferError:
                # A native user still exports this mapping, so unmapping would
                # let the NIC write into reused address space. Keep it mapped;
                # dropping the fd and the pathname below is still safe.
                retained = True
                logger.warning(
                    "Keeping %s mapped: buffers are still exported to native users",
                    self.mmap_path,
                )
            except Exception:
                logger.warning("Failed to close mmap_obj", exc_info=True)
            if not retained:
                self.mmap_obj = None
        if self.fd is not None:
            try:
                os.close(self.fd)
            except Exception:
                logger.warning("Failed to close fd %s", self.fd, exc_info=True)
            self.fd = None

    def _unlink_for_abort(self) -> None:
        try:
            self._unlink()
        except Exception:
            logger.warning("Failed to unlink path %s", self.mmap_path, exc_info=True)

    def cleanup(self) -> None:
        """Release this process's mapping.

        Also unlinks the default path when this process created it for its
        peers. A SIGKILL before the owner's unlink still leaks that file;
        #73343 reclaims it.
        """
        if self._created_for_peers and self.fd is not None:
            self._unlink_for_abort()
        self._cleanup_local_resources()

    def abort_startup_cleanup(self) -> None:
        """Release local resources and remove a region from failed startup."""
        self._cleanup_local_resources()
        self._unlink_for_abort()
