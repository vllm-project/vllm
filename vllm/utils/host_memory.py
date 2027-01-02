# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory registration for CUDA/HIP/XPU DMA transfers, exact-size pinned
allocation, and core dump exclusion."""

import ctypes
import functools
import math
import mmap
import sys
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.platform_utils import is_pin_memory_available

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


# cudaHostAllocPortable | cudaHostAllocMapped (hipHostMallocPortable |
# hipHostMallocMapped have the same values). Mapped keeps the buffer usable
# by get_accelerator_view_from_cpu_tensor.
_HOST_ALLOC_FLAGS = 0x1 | 0x2


def empty_pinned(
    size: int | Sequence[int],
    dtype: torch.dtype,
    *,
    stride: Sequence[int] | None = None,
) -> torch.Tensor:
    """Return an uninitialized pinned CPU tensor that pins exactly its size.

    Meant for buffers that live as long as the process. On CUDA and ROCm the
    memory comes from cudaHostAlloc / hipHostMalloc and is freed when the last
    tensor viewing it is collected; the caller must not drop it while an
    asynchronous copy still reads or writes it, nor during a CUDA graph
    capture (cudaFreeHost synchronizes). Elsewhere this falls back to
    torch's pinned allocator (still rounded), or to pageable memory when
    pinning is unavailable.

    Args:
        size: Shape of the tensor, or its length if an int.
        dtype: Element type of the tensor.
        stride: Strides in elements; contiguous for `size` when omitted.

    Raises:
        ValueError: `size` and `stride` span a negative byte count or
            more than fits in a size_t.
        RuntimeError: cudaHostAlloc / hipHostMalloc failed. There is no
            fallback to torch's pinned allocator, which would ask for up to
            twice the bytes.

    """
    shape = (size,) if isinstance(size, int) else tuple(size)
    strides = (
        tuple(stride)
        if stride is not None
        else torch.empty(shape, device="meta").stride()
    )
    if not is_pin_memory_available():
        return torch.empty_strided(shape, strides, dtype=dtype, device="cpu")
    numel = 0
    if all(shape):
        numel = 1 + sum((dim - 1) * step for dim, step in zip(shape, strides))
    nbytes = numel * dtype.itemsize
    if not current_platform.is_cuda_alike() or nbytes == 0:
        return torch.empty_strided(
            shape, strides, dtype=dtype, device="cpu", pin_memory=True
        )
    return _alloc(nbytes).view(dtype).as_strided(shape, strides)


def _alloc(nbytes: int) -> torch.Tensor:
    """Allocate with cudaHostAlloc / hipHostMalloc; free with the last view."""
    # ctypes would wrap a size_t silently, so cudaHostAlloc gets a smaller size.
    if not 0 < nbytes <= sys.maxsize:
        raise ValueError(f"cannot pin {nbytes} bytes")
    torch.cuda.init()  # otherwise is_pinned() reports False for this memory
    cudart = _cudart()
    ptr, status = cudart.cudaHostAlloc(nbytes, _HOST_ALLOC_FLAGS)
    if status != 0:
        cudart.cudaGetLastError()  # or the next launch check raises this
        raise RuntimeError(
            f"cudaHostAlloc/hipHostMalloc failed with status {status} "
            f"for {nbytes / 1e9:.2f} GB"
        )
    buffer = (ctypes.c_uint8 * nbytes).from_address(ptr)
    release = weakref.finalize(buffer, _free_host, cudart, ptr)
    # The OS reclaims everything at exit, after the runtime may be gone.
    release.atexit = False  # type: ignore[misc]  # typeshed omits it from slots
    return torch.frombuffer(buffer, dtype=torch.uint8)


def _free_host(cudart, ptr: int) -> None:
    if err := cudart.cudaFreeHost(ptr):
        cudart.cudaGetLastError()  # or the next launch check raises this
        # A finalizer cannot raise; a silent failure would leak page-locked RAM.
        logger.warning("cudaFreeHost/hipHostFree failed: %s", host_error_text(err))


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
