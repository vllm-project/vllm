# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory registration for CUDA/HIP/XPU DMA transfers, and core dump exclusion."""

import ctypes
import errno
import functools
import math
import mmap
import os
import re
import sys
import time
import weakref
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

logger = init_logger(__name__)

HOST_REGISTER_CHUNK_BYTES = 256 << 30


def exclude_from_core_dump(mmap_obj: mmap.mmap) -> None:
    """Leave the mapping out of core dumps (MADV_DONTDUMP, Linux 3.4+).

    A CPU KV cache can be hundreds of GiB, so a crashing worker would
    otherwise write all of it to disk. Failure only costs a larger dump.
    """
    madv_dontdump = getattr(mmap, "MADV_DONTDUMP", None)
    if madv_dontdump is None:
        return
    try:
        mmap_obj.madvise(madv_dontdump)
    except OSError as e:
        logger.warning(
            "MADV_DONTDUMP failed; core dumps will include the CPU KV cache: %s", e
        )


@functools.cache
def _cudart() -> "CudaRTLibrary":
    # torch.cuda.cudart() has no cudaGetLastError to drain a failure with.
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    return CudaRTLibrary()


def register_host_range(ptr: int, nbytes: int) -> int:
    """Register a host range; return the error code, clearing it on failure
    so the next kernel launch check does not raise it."""
    if current_platform.is_xpu():
        return 0 if torch.ops._C.xpu_host_register(ptr, nbytes) else 1
    cudart = _cudart()
    err = cudart.cudaHostRegister(ptr, nbytes, 0)
    if err != 0:
        cudart.cudaGetLastError()
    return err


def unregister_host_range(ptr: int) -> int:
    """Unregister a range from register_host_range; return the error code."""
    if current_platform.is_xpu():
        return 0 if torch.ops._C.xpu_host_unregister(ptr) else 1
    cudart = _cudart()
    err = cudart.cudaHostUnregister(ptr)
    if err != 0:
        cudart.cudaGetLastError()
    return err


def host_error_text(err: int) -> str:
    """Describe an error code returned by the (un)register helpers."""
    if current_platform.is_xpu():
        return f"xpu_host_(un)register failed (code={err})"
    return f"{_cudart().cudaGetErrorString(ctypes.c_int(err))} (code={err})"


def pin_tensor(tensor: torch.Tensor) -> None:
    """Register one CPU range, bypassing the caching host allocator's rounding."""
    if (err := register_host_range(tensor.data_ptr(), tensor.nbytes)) != 0:
        raise RuntimeError(f"Host memory registration failed: {host_error_text(err)}.")


def unpin_tensor(tensor: torch.Tensor) -> None:
    """Unregister exactly the range passed to pin_tensor."""
    if (err := unregister_host_range(tensor.data_ptr())) != 0:
        raise RuntimeError(
            f"Host memory unregistration failed: {host_error_text(err)}."
        )


MADV_COLLAPSE = 25  # Linux 6.1+; absent from Python's mmap module.


def _unregister_mapping(mapping: mmap.mmap, pointer: int) -> None:
    # The numpy owner (retained by every tensor view, including cached UVA
    # views) keeps the mapping alive until CUDA releases the registration.
    if (err := unregister_host_range(pointer)) != 0:
        logger.warning_once("cudaHostUnregister failed: %s", host_error_text(err))


def collapse_huge_pages(pointer: int, num_bytes: int) -> None:
    """Best-effort MADV_COLLAPSE (Linux >= 6.1) of ranges that faulted small.

    Only useful before the range is pinned: MADV_COLLAPSE cannot migrate
    GUP-pinned pages.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    chunk = 1 << 30
    for start in range(0, num_bytes, chunk):
        length = min(chunk, num_bytes - start)
        for attempt in range(3):
            if libc.madvise(pointer + start, length, MADV_COLLAPSE) == 0:
                break
            err = ctypes.get_errno()
            if err != errno.EAGAIN or attempt == 2:
                if err == errno.EINVAL:  # expected below Linux 6.1
                    logger.debug("MADV_COLLAPSE unavailable; keeping existing pages")
                else:
                    logger.warning_once("MADV_COLLAPSE failed: %s", os.strerror(err))
                break
            # EAGAIN is temporary compaction contention (MADV_COLLAPSE is
            # synchronous, not khugepaged); pause and retry just this chunk.
            time.sleep(1.0)


def thp_mode() -> str:
    """Active mode of transparent_hugepage/enabled ('' if unreadable)."""
    try:
        with open("/sys/kernel/mm/transparent_hugepage/enabled") as f:
            m = re.search(r"\[(\w+)\]", f.read())
        return m.group(1) if m else ""
    except OSError:
        return ""


def huge_page_coverage(pointer: int, num_bytes: int) -> tuple[int, int]:
    """(resident_bytes, huge_page_bytes) of [pointer, pointer + num_bytes).

    Reads Rss and AnonHugePages from /proc/self/smaps: the only evidence that
    the kernel really handed out anonymous transparent huge pages. Each VMA's
    totals are scaled by the fraction of it the range covers, so partial
    ranges are estimates; whole VMAs are exact.
    """
    mapped = huge = 0
    end = pointer + num_bytes
    try:
        with open("/proc/self/smaps") as f:
            overlap = size = 0
            for line in f:
                fields = line.split()
                if ":" not in fields[0]:
                    lo, hi = (int(v, 16) for v in fields[0].split("-"))
                    size = hi - lo
                    overlap = max(0, min(hi, end) - max(lo, pointer))
                elif overlap:
                    if fields[0] == "Rss:":
                        mapped += int(fields[1]) * 1024 * overlap // size
                    elif fields[0] == "AnonHugePages:":
                        huge += int(fields[1]) * 1024 * overlap // size
    except (OSError, IndexError, ValueError):
        pass
    return mapped, huge


def finalize_huge_pages(tensor: torch.Tensor) -> None:
    """Post-load huge-page coverage report for a pinned host table.

    The range is already GUP-pinned, so MADV_COLLAPSE cannot raise coverage
    here; the prefault before registration established it. Warn when no huge
    pages survived so the operator knows lookups will be slower.
    """
    if not tensor.numel():
        return
    mapped, huge = huge_page_coverage(tensor.data_ptr(), tensor.nbytes)
    pct = 100.0 * huge / mapped if mapped else 0.0
    msg = (
        f"Host table: {mapped / 2**20:.0f} MiB resident, "
        f"{huge / 2**20:.0f} MiB in huge pages ({pct:.0f}%)"
    )
    if huge == 0:
        logger.warning(
            "%s. No huge pages: expect slower lookups (one TLB miss per row); "
            "transparent_hugepage/enabled is '%s'",
            msg,
            thp_mode() or "unreadable",
        )
    else:
        logger.info(msg)


def allocate_registered_host_memory(
    num_bytes: int, *, huge_pages: bool = False
) -> torch.Tensor | None:
    """Exact-size registered host bytes, or None to fall back to pin_memory.

    Private anonymous mapping only (never shared/file-backed). With
    ``huge_pages``, advise MADV_HUGEPAGE, prefault, and best-effort collapse
    before pinning so the pages can be huge; every failure path returns None
    and the caller keeps its ordinary pin_memory allocation.
    """
    if (
        num_bytes <= 0
        or sys.platform != "linux"
        or not current_platform.is_cuda_alike()
    ):
        return None
    try:
        mapping = mmap.mmap(-1, num_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        # A fork must not copy-on-write the pinned pages into the child.
        mapping.madvise(mmap.MADV_DONTFORK)
        exclude_from_core_dump(mapping)
        if huge_pages:
            mapping.madvise(mmap.MADV_HUGEPAGE)
        owner = np.frombuffer(mapping, dtype=np.uint8)
        pointer = owner.ctypes.data
        if huge_pages:
            # Fault the pages in before CUDA pins them, so they can be huge.
            owner[:: mmap.PAGESIZE] = 0
            collapse_huge_pages(pointer, num_bytes)
        if (err := register_host_range(pointer, num_bytes)) != 0:
            logger.warning_once(
                "cudaHostRegister failed: %s; using pin_memory.", host_error_text(err)
            )
            return None
    except (AssertionError, AttributeError, OSError) as exc:
        logger.warning_once("Host table allocation failed (%s); using pin_memory.", exc)
        return None
    finalizer = weakref.finalize(owner, _unregister_mapping, mapping, pointer)
    finalizer.atexit = False  # type: ignore[misc]
    table = torch.from_numpy(owner)
    # The UVA view would otherwise silently use a private pinned copy.
    if not table.is_pinned():
        logger.warning_once("CUDA did not pin the host table; using pin_memory.")
        return None
    return table


def host_registration_ranges(
    tensor_sizes: list[int],
    num_blocks: int,
    total_size: int,
    max_chunk_bytes: int = HOST_REGISTER_CHUNK_BYTES,
    *,
    page_size: int = mmap.PAGESIZE,
) -> tuple[tuple[int, int], ...]:
    """Split a shared pool without bisecting any tensor's host block.

    Keep registration boundaries aligned to the backing pages. CUDA batch
    copies reject descriptors spanning adjacent registrations.
    """
    if total_size % page_size:
        raise ValueError("Host pool must be page aligned.")
    if max_chunk_bytes < page_size:
        raise ValueError("Host registration chunks must span at least one page.")

    tensors: list[tuple[int, int, int]] = []
    tensor_start = 0
    for tensor_size in tensor_sizes:
        if tensor_size % num_blocks:
            raise ValueError(
                f"Host tensor size {tensor_size} is not divisible by "
                f"{num_blocks} blocks."
            )
        tensor_end = tensor_start + tensor_size
        tensors.append((tensor_start, tensor_end, tensor_size // num_blocks))
        tensor_start = tensor_end
    if tensor_start > total_size:
        raise ValueError("Host tensors exceed the shared host pool.")

    def last_safe_boundary(lower: int, upper: int) -> int | None:
        best = None
        for start, end, block_bytes in tensors:
            first_block = max(0, (lower - start) // block_bytes + 1)
            last_block = min(num_blocks, (min(upper, end) - start) // block_bytes)
            if first_block > last_block:
                continue
            divisor = math.gcd(block_bytes, page_size)
            if start % divisor:
                continue
            period = page_size // divisor
            if period == 1:
                residue = 0
            else:
                # Find block boundaries that are also backing-page boundaries.
                residue = (
                    (-start // divisor) * pow(block_bytes // divisor, -1, period)
                ) % period
            block = last_block - (last_block - residue) % period
            if block >= first_block:
                candidate = start + block * block_bytes
                best = candidate if best is None else max(best, candidate)

        if upper >= tensor_start:
            candidate = upper // page_size * page_size
            if candidate >= tensor_start and candidate > lower:
                best = candidate if best is None else max(best, candidate)
        return best

    ranges: list[tuple[int, int]] = []
    start = 0
    while total_size - start > max_chunk_bytes:
        end = last_safe_boundary(start, start + max_chunk_bytes)
        if end is None:
            raise ValueError(
                "No block and page boundary fits the registration chunk limit."
            )
        ranges.append((start, end))
        start = end
    ranges.append((start, total_size))
    return tuple(ranges)
