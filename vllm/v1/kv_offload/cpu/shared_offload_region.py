# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import ctypes
import errno
import fcntl
import fnmatch
import functools
import glob
import math
import mmap
import os
import shutil
import time
from collections.abc import Callable, Iterator, Sequence
from ctypes import c_int, c_long, c_size_t, c_void_p
from stat import S_ISREG
from typing import Protocol

import numpy as np
import regex as re
import torch

from vllm.distributed.device_communicators.shm_broadcast import (
    SHM_PATH,
    check_shm_free_space,
)
from vllm.logger import init_logger
from vllm.utils.host_memory import exclude_from_core_dump
from vllm.utils.math_utils import cdiv, round_up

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
_MAP_FIXED = 0x10
# Page-cache inserts are serialized per shm file, capping pre-faulting of one
# file near 10 GiB/s; smaller segments are not worth a file.
_MIN_SEGMENT_BYTES = 1 << 30
# Split the shared region into this many shm files so workers pre-fault them
# in parallel (page-cache inserts are serialized per file).
REGION_SEGMENTS = 32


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


# Files the startup sweep manages: default-path regions and their segments,
# named "<first file>.<index>" with index >= 1.
_REGION_GLOB = "vllm_offload_*.mmap"
_SEGMENT_NAME = re.compile(r"(vllm_offload_.*\.mmap)\.[1-9][0-9]*", re.DOTALL)
_OPEN_TIMEOUT_S = 30.0


def _in_shm_dir(path: str) -> bool:
    try:
        return os.path.samefile(os.path.dirname(path) or ".", SHM_PATH)
    except (FileNotFoundError, NotADirectoryError):
        return False


def _in_region_namespace(path: str) -> bool:
    """Whether `path` names a region's first file that the sweep manages."""
    return _in_shm_dir(path) and fnmatch.fnmatchcase(
        os.path.basename(path), _REGION_GLOB
    )


def _names_fd(path: str, fd: int) -> bool:
    """Whether `path` still names the file open at `fd`."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return False
    fst = os.fstat(fd)
    return (st.st_dev, st.st_ino) == (fst.st_dev, fst.st_ino)


def _open_region_fd(
    path: str,
    hold_liveness_lock: bool,
    timeout: float = _OPEN_TIMEOUT_S,
    *,
    allow_create: bool = True,
) -> tuple[int, bool]:
    """Open or create a region's first file. Returns (fd, created).

    With `hold_liveness_lock`, the fd holds a shared flock until it is closed.
    The kernel drops the lock however the process exits, so a region whose
    first file can be locked exclusively has no live opener (see
    `_reclaim_orphaned_regions`). If a sweep reclaimed the file before the
    lock was taken, the name no longer refers to it and the open is retried.
    """
    deadline = time.monotonic() + timeout
    while True:
        fd: int | None = None
        created = False
        if allow_create:
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                created = True
            except FileExistsError:
                pass
        if fd is None:
            try:
                fd = os.open(path, os.O_RDWR)
            except FileNotFoundError:
                if not allow_create:
                    raise ValueError(
                        f"{path} is reserved for vLLM-managed KV offload "
                        "regions; a custom path there can only join one"
                    ) from None
                if not hold_liveness_lock:
                    raise
                # reclaimed between the two opens; retry
        if fd is not None:
            if not hold_liveness_lock:
                return fd, created
            try:
                _lock_shared_until(fd, path, deadline)
                if _names_fd(path, fd):
                    return fd, created
            except BaseException:
                os.close(fd)
                raise
            os.close(fd)
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"Gave up opening KV offload region {path} after {timeout} s: "
                "it kept being reclaimed"
            )


def _lock_shared_until(fd: int, path: str, deadline: float) -> None:
    # Bounded, so a sweep that stalls while holding LOCK_EX cannot hang startup.
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for the lock on KV offload region {path}"
                ) from None
            time.sleep(min(0.005, remaining))


def _is_own_regular_file(st: os.stat_result) -> bool:
    return S_ISREG(st.st_mode) and st.st_uid == os.geteuid()


def _segment_paths(first: str) -> list[str]:
    # Unlike glob, scandir raises if the directory cannot be listed (EMFILE,
    # for one), so a failed listing is not mistaken for a region without
    # segments.
    head = os.path.basename(first)
    paths = []
    with os.scandir(os.path.dirname(first)) as entries:
        for entry in entries:
            match = _SEGMENT_NAME.fullmatch(entry.name)
            if match is not None and match.group(1) == head:
                paths.append(entry.path)
    return sorted(paths, key=lambda p: int(p.rsplit(".", 1)[1]))


def _unlink_own_file(path: str) -> bool:
    """Unlink `path` if it is a regular file owned by this user, or gone."""
    try:
        if not _is_own_regular_file(os.lstat(path)):
            return False
        os.unlink(path)
    except FileNotFoundError:
        pass
    return True


def _reclaim_orphaned_regions(shm_dir: str) -> None:
    """Unlink regions in `shm_dir` that no live process holds.

    A crash between the first worker creating a region and the scheduler
    unlinking it leaves the files behind, and the next launch uses a new
    engine_id, so nothing else removes them. A region is reclaimed only if
    its first file and segments are regular files owned by this user. The
    first file goes last, here and in `SharedOffloadRegion._unlink()`, so an
    interrupted unlink is finished by the next sweep. The inode re-check
    narrows, but cannot close, the window in which another engine re-creates
    the same name before the unlink; that needs a pinned engine_id.
    """
    for path in glob.glob(os.path.join(glob.escape(shm_dir), _REGION_GLOB)):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            continue  # already gone, a symlink, or not ours to open
        try:
            if not _is_own_regular_file(os.fstat(fd)):
                continue
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                continue  # a live process holds this region
            if not _names_fd(path, fd):
                continue
            try:
                segments = _segment_paths(path)
                # Check every segment before removing any, so a region with a
                # file that is not ours is left whole.
                if all(_is_own_regular_file(os.lstat(p)) for p in segments) and all(
                    _unlink_own_file(p) for p in segments
                ):
                    os.unlink(path)
                    logger.warning(
                        "Reclaimed KV offload region %s (%d files) left by a "
                        "process that exited",
                        path,
                        len(segments) + 1,
                    )
                else:
                    logger.warning(
                        "Kept KV offload region %s: a segment file is not a "
                        "regular file owned by this user",
                        path,
                    )
            except OSError:
                logger.warning("Failed to reclaim %s", path, exc_info=True)
        finally:
            os.close(fd)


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
    The exception is a custom path that uses the default naming in SHM_PATH
    (`vllm_offload_*.mmap`): it may only join an existing region, by that
    first-file name (file symlink and hard-link aliases are unsupported).
    Default-path openers hold a shared flock on the first file and, before
    opening, reclaim any such region that no process holds, left by a crash
    during startup.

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
        registrar: HostRegistrar | None = None,
        layer_major: bool = False,
        tensor_page_sizes: Sequence[int] | None = None,
    ) -> None:
        assert not private or (
            unlink_owner and barrier is None and populate_shard is None
        )
        assert not (private and join_only)
        self.page_size = mmap.PAGESIZE
        assert kv_bytes_per_chunk % self.page_size == 0
        # The runtime that registered pinned ranges is also the one that
        # unregisters them, so cleanup cannot cross platform APIs.
        self._registrar = registrar or _NOOP_REGISTRAR

        self.num_chunks = num_chunks
        self._row_stride = kv_bytes_per_chunk
        self.total_size_bytes = self.num_chunks * self._row_stride
        self.cpu_page_size = cpu_page_size

        self.mmap_path = mmap_path or os.path.join(
            SHM_PATH, f"vllm_offload_{engine_id}.mmap"
        )
        num_segments = min(num_segments, self.total_size_bytes // _MIN_SEGMENT_BYTES)
        alignment = 2 << 20 if num_chunks == 1 else self._row_stride
        segment_bytes = round_up(
            cdiv(self.total_size_bytes, max(1, num_segments)), alignment
        )
        # (path, offset, length) per file.
        self._segments = [
            (
                f"{self.mmap_path}.{i}" if i else self.mmap_path,
                offset,
                min(segment_bytes, self.total_size_bytes - offset),
            )
            for i, offset in enumerate(range(0, self.total_size_bytes, segment_bytes))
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
            if mmap_path:
                if _SEGMENT_NAME.fullmatch(os.path.basename(mmap_path)) and _in_shm_dir(
                    mmap_path
                ):
                    raise ValueError(
                        f"{mmap_path} is reserved for KV offload region segments"
                    )
            else:
                if os.path.basename(engine_id) != engine_id:
                    raise ValueError("engine_id must be a single path component")
                # A join-only opener maps a region its workers already hold;
                # reclaiming is for the opener that may create one.
                if not join_only:
                    _reclaim_orphaned_regions(SHM_PATH)
            # The sweep reclaims unheld files under these names, so a custom
            # path there may join a vLLM-managed region but not create one
            # that the caller keeps for later openers.
            managed = _in_region_namespace(self.mmap_path)
            self.fd, created = _open_region_fd(
                self.mmap_path,
                hold_liveness_lock=managed,
                allow_create=not (mmap_path and managed),
            )
            if not created:
                # Joiner path — another worker won O_EXCL. Wait for the file
                # to reach expected size.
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
                        _unlink_own_file(path)
                if creator_memory_check is not None:
                    creator_memory_check(self.total_size_bytes)
                region_dir = os.path.dirname(os.path.abspath(self.mmap_path))
                check_shm_free_space(
                    self.total_size_bytes,
                    shm_path=region_dir,
                    allocation_name=f"CPU KV offload shared region in {region_dir}",
                )
                for path, _, length in self._segments[1:]:
                    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                    try:
                        stat = os.fstat(fd)
                        self._mmap_identities[path] = (stat.st_dev, stat.st_ino)
                        os.ftruncate(fd, length)
                    finally:
                        os.close(fd)
                # Joiners wait for the first file, so size it last.
                os.ftruncate(self.fd, self._segments[0][2])
                logger.info(
                    "Created mmap file %s (%.2f GB)",
                    self.mmap_path,
                    self.total_size_bytes / 1e9,
                )

            single = len(self._segments) == 1
            if single:
                self.mmap_obj = mmap.mmap(
                    self.fd,
                    self.total_size_bytes,
                    flags=mmap.MAP_SHARED,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE,
                )
            else:
                reservation = os.memfd_create("vllm_offload_reservation")
                try:
                    os.ftruncate(reservation, self.total_size_bytes)
                    self.mmap_obj = mmap.mmap(
                        reservation,
                        self.total_size_bytes,
                        flags=mmap.MAP_SHARED,
                        prot=mmap.PROT_READ | mmap.PROT_WRITE,
                    )
                finally:
                    os.close(reservation)
                self._map_segments()
            exclude_from_core_dump(self.mmap_obj)
            if barrier is not None:
                barriers_remaining -= 1
                barrier()
            if populate_shard is not None:
                if unlink_owner:
                    self._unlink()
                populate_write_fn = _get_populate_write_fn(self.mmap_obj)
                index, count = populate_shard
                share = round_up(cdiv(self.total_size_bytes, count), self.page_size)
                start = min(index * share, self.total_size_bytes)
                if start < self.total_size_bytes:
                    length = min(share, self.total_size_bytes - start)
                    populate_write_fn(self.mmap_obj, start, length)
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
            self._mmap_view = memoryview(self.mmap_obj)
            self._base = torch.frombuffer(self._mmap_view, dtype=torch.int8)
            self._views = []
            self.is_pinned = False
            self.pinned_addresses = []

            if populate_shard is not None or not populate:
                return
            self._initialize_buffer(rank, cpu_page_size)
        except Exception:
            self._views.clear()
            self._base = None
            if self._mmap_view is not None:
                self._mmap_view.release()
                self._mmap_view = None
            self.abort_startup_cleanup()
            raise

    def _initialize_buffer(self, rank: int | None, cpu_page_size: int) -> None:
        assert self.mmap_obj is not None
        populate_write_fn = _get_populate_write_fn(self.mmap_obj)

        if rank is not None:
            _t0 = time.perf_counter()
            for offset, length in self.iter_worker_slot_ranges():
                populate_write_fn(self.mmap_obj, offset, length)
            logger.debug(
                "MADV_POPULATE_WRITE loop: %d chunks in %.3f s",
                self.num_chunks,
                time.perf_counter() - _t0,
            )
        else:
            _t0 = time.perf_counter()
            populate_write_fn(self.mmap_obj, 0, self.total_size_bytes)
            logger.debug(
                "MADV_POPULATE_WRITE entire region: %.3f s",
                time.perf_counter() - _t0,
            )

    def _map_segments(self) -> None:
        """Replace the anonymous mapping with the segment files, back to back."""
        assert self.mmap_obj is not None and self.fd is not None
        base = ctypes.addressof(ctypes.c_char.from_buffer(self.mmap_obj))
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
        """Unlink only segment paths that still name this generation.

        The first file goes last: while it exists, its lock keeps the startup
        sweep away, and once it is unlocked the sweep can finish the rest.
        """
        for path, _, _ in reversed(self._segments):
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
        addr = self.base_tensor.data_ptr() + offset
        if _libc_madvise()(addr, length, _MADV_POPULATE_WRITE) == 0:
            return
        err = ctypes.get_errno()
        if err != errno.EINVAL:
            raise OSError(err, os.strerror(err))
        assert self.mmap_obj is not None
        _fallback_populate_write(self.mmap_obj, offset, length)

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
        # Unlink while still holding the region's lock, then release it.
        try:
            self._unlink_for_abort()
        finally:
            self._cleanup_local_resources()
