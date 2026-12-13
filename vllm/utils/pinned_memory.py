# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact-size pinned host memory.

`pin_memory()` and `pin_memory=True` go through torch's caching host
allocator, which rounds every block up to the next power of two. A buffer that
lives for the whole process gains nothing from that cache, and one sized just
above a power of two pins up to twice its size in page-locked RAM.
"""

import ctypes
import sys
import weakref
from collections.abc import Sequence

import torch

from vllm.utils.platform_utils import is_pin_memory_available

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
    from vllm.platforms import current_platform

    numel = 0
    if all(shape):
        numel = 1 + sum((dim - 1) * step for dim, step in zip(shape, strides))
    nbytes = numel * dtype.itemsize
    if not current_platform.is_cuda_alike() or nbytes == 0:
        return torch.empty_strided(
            shape, strides, dtype=dtype, device="cpu", pin_memory=True
        )
    return _alloc(nbytes).view(dtype).as_strided(shape, strides)


def _cudart():
    from vllm.utils.host_memory import _cudart as cached_cudart

    # Otherwise is_pinned() reports False for this memory.
    torch.cuda.init()
    return cached_cudart()


def _alloc(nbytes: int) -> torch.Tensor:
    """Allocate with cudaHostAlloc / hipHostMalloc; free with the last view."""
    # ctypes would wrap a size_t silently, so cudaHostAlloc gets a smaller size.
    if not 0 < nbytes <= sys.maxsize:
        raise ValueError(f"cannot pin {nbytes} bytes")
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
    if cudart.cudaFreeHost(ptr):
        cudart.cudaGetLastError()  # or the next launch check raises this
