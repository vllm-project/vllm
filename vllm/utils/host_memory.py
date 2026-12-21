# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory registration for CUDA/HIP/XPU DMA transfers, and core dump exclusion."""

import ctypes
import functools
import math
import mmap
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

logger = init_logger(__name__)

HOST_REGISTER_CHUNK_BYTES = 256 << 30
_XPU_HOST_OP_FAILED = -1  # The XPU ops return bool, not a native error code.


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
    """Register a host range; return zero on success or a nonzero error code.

    CUDA/HIP errors are cleared so the next kernel launch check does not
    raise them. XPU reports a generic failure code.
    """
    from vllm.platforms import current_platform

    if current_platform.is_xpu():
        return 0 if torch.ops._C.xpu_host_register(ptr, nbytes) else _XPU_HOST_OP_FAILED

    cudart = _cudart()
    err = cudart.cudaHostRegister(ptr, nbytes, 0)
    if err != 0:
        cudart.cudaGetLastError()
    return err


def unregister_host_range(ptr: int) -> int:
    """Unregister a range from register_host_range; return the error code."""
    from vllm.platforms import current_platform

    if current_platform.is_xpu():
        return 0 if torch.ops._C.xpu_host_unregister(ptr) else _XPU_HOST_OP_FAILED

    cudart = _cudart()
    err = cudart.cudaHostUnregister(ptr)
    if err != 0:
        cudart.cudaGetLastError()
    return err


def host_error_text(err: int) -> str:
    """Describe an error code returned by the (un)register helpers."""
    from vllm.platforms import current_platform

    if current_platform.is_xpu():
        return "XPU host memory operation failed"
    return f"{_cudart().cudaGetErrorString(ctypes.c_int(err))} (code={err})"


def pin_tensor(tensor: torch.Tensor) -> None:
    """Register one CPU range, bypassing the caching host allocator's rounding."""
    if (err := register_host_range(tensor.data_ptr(), tensor.nbytes)) != 0:
        raise RuntimeError(f"Host registration failed: {host_error_text(err)}.")


def unpin_tensor(tensor: torch.Tensor) -> None:
    """Unregister exactly the range passed to pin_tensor."""
    if (err := unregister_host_range(tensor.data_ptr())) != 0:
        raise RuntimeError(f"Host unregistration failed: {host_error_text(err)}.")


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
