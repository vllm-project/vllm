# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Uncached (MTYPE UC) device memory for the mono kernel's hand-off buffers.

``K31_UC_SCRATCH=1`` allocates the joined kernel's device-scope hand-off
buffers (the runner scratch, the K1 premix/relay bank and the DSA exit
scratch) with ``hipExtMallocWithFlags(hipDeviceMallocUncached)`` instead of
torch's coarse-grained allocator. The kernels are unchanged: they already use
device-scope (SC1) loads and stores on these buffers, which on uncached
memory skip the per-XCD L2 (measured CTA-to-CTA round trip on MI355X:
1.07-1.20 us coarse, 0.80-0.87 us uncached). The allocations live for the
process lifetime and are invisible to torch's caching allocator (about
13 MB per rank).
"""

import ctypes
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

HIP_DEVICE_MALLOC_UNCACHED = 0x3  # hip_runtime_api.h
_HIP: list = []
_KEEP: list = []


def enabled() -> bool:
    return os.getenv("K31_UC_SCRATCH", "0") == "1"


class _DeviceBytes:
    """A non-owning view of ``nbytes`` bytes at a raw device address."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


def _hip():
    if not _HIP:
        lib = None
        # torch's own HIP runtime, never a second copy of it
        for name in ("libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"):
            try:
                lib = ctypes.CDLL(name, mode=os.RTLD_NOLOAD)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("torch's libamdhip64 is not loaded")
        lib.hipExtMallocWithFlags.restype = ctypes.c_int
        lib.hipExtMallocWithFlags.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint,
        ]
        lib.hipMemset.restype = ctypes.c_int
        lib.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        lib.hipDeviceSynchronize.restype = ctypes.c_int
        lib.hipGetDevice.restype = ctypes.c_int
        lib.hipGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        _HIP.append(lib)
    return _HIP[0]


def zeros(nbytes: int, device: torch.device) -> torch.Tensor:
    """A zeroed uncached uint8 buffer of ``nbytes`` on ``device`` (the current
    device), as a non-owning tensor kept alive for the process lifetime."""
    hip = _hip()
    dev = ctypes.c_int(-1)
    if hip.hipGetDevice(ctypes.byref(dev)) != 0 or dev.value != device.index:
        raise RuntimeError(f"uncached allocation on {device}, current {dev.value}")
    size = -(-int(nbytes) // 4096) * 4096
    ptr = ctypes.c_void_p()
    err = hip.hipExtMallocWithFlags(
        ctypes.byref(ptr), ctypes.c_size_t(size), HIP_DEVICE_MALLOC_UNCACHED
    )
    if err != 0 or not ptr.value:
        raise torch.OutOfMemoryError(f"hipExtMallocWithFlags({size}) failed: {err}")
    if hip.hipMemset(ptr, 0, ctypes.c_size_t(size)) != 0:
        raise RuntimeError("hipMemset on uncached memory failed")
    if hip.hipDeviceSynchronize() != 0:
        raise RuntimeError("hipDeviceSynchronize failed")
    out = torch.as_tensor(_DeviceBytes(ptr.value, int(nbytes)), device=device)
    if (
        out.data_ptr() != ptr.value
        or out.device != device
        or out.nbytes != int(nbytes)
        or out.dtype != torch.uint8
        or not out.is_contiguous()
    ):
        raise RuntimeError("uncached buffer is not aliased by its tensor")
    _KEEP.append((ptr.value, size, out))
    logger.info_once("K31_UC_SCRATCH: hand-off buffers in uncached device memory")
    return out


def hand_off_zeros(nbytes: int, device: torch.device) -> torch.Tensor:
    """``torch.zeros(nbytes, uint8)``, uncached under ``K31_UC_SCRATCH=1``."""
    if enabled():
        return zeros(nbytes, device)
    return torch.zeros(nbytes, dtype=torch.uint8, device=device)
