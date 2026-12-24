# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/mono/runtime/peer_memory.py
"""Uncached device memory for the launches' mailboxes."""

import ctypes
import functools

_DEVICE_MALLOC_UNCACHED = 0x3
_GRANULE = 2 << 20
# Kept until the process exits: pages a kernel used uncached, once freed and reused
# by ordinary allocations, gave later kernels stale cache lines on MI355X.
_RETIRED: list[int] = []


@functools.cache
def _hip() -> ctypes.CDLL:
    """The HIP runtime torch loaded, not a second copy."""
    path = "libamdhip64.so"
    with open("/proc/self/maps") as maps:
        for line in maps:
            if "libamdhip64" in line:
                path = line.split()[-1]
                break
    lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    lib.hipExtMallocWithFlags.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_uint,
    ]
    lib.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    return lib


class UncachedBuffer:
    """`nbytes` zeroed bytes on the current device."""

    def __init__(self, nbytes: int) -> None:
        size = -(-nbytes // _GRANULE) * _GRANULE
        ptr = ctypes.c_void_p()
        err = _hip().hipExtMallocWithFlags(
            ctypes.byref(ptr), size, _DEVICE_MALLOC_UNCACHED
        )
        if err or not ptr.value:
            raise MemoryError(f"hipExtMallocWithFlags({size}) failed: {err}")
        self.address = int(ptr.value)
        if err := _hip().hipMemset(ptr, 0, size):
            raise RuntimeError(f"hipMemset failed: {err}")

    def retire(self) -> None:
        _RETIRED.append(self.address)
