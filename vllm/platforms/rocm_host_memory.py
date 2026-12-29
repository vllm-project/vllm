# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory the GPU can access, allocated with HIP VMM instead of
hipHostMalloc.

hipHostMalloc memory is a KFD userptr range: when the kernel migrates any of
its pages (e.g. memory compaction), KFD evicts every GPU queue of the process
until the range is revalidated. HIP VMM host allocations are TTM pages, which
compaction does not move. The CPU maps them through their exported dmabuf FDs.
"""

import ctypes
import functools
import mmap
import os
import weakref
from collections.abc import Sequence
from types import SimpleNamespace

import psutil
import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.cpu_resource_utils import get_memory_node_info
from vllm.utils.math_utils import round_up

logger = init_logger(__name__)

# Allocations are created in chunks, so the creator can stop before draining
# memory.
CHUNK_BYTES = 2 << 30
# Fraction of host memory left to other allocations.
NUMA_RESERVE_FRACTION = 0.05
# Smaller UVA buffers stay pinned: each allocation takes at least one granule.
UVA_MIN_BYTES = 1 << 20

_PINNED = 1
_GRANULARITY_RECOMMENDED = 1
_POSIX_FD = 1
_LOCATION_DEVICE = 1
_LOCATION_HOST_NUMA = 3
_PROT_READWRITE = 3
# Missing from the mmap module.
_PROT_NONE = 0
_MAP_FIXED = 0x10


class _Location(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _AllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _Location),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", ctypes.c_uint32),
    ]


class _AccessDesc(ctypes.Structure):
    _fields_ = [("location", _Location), ("flags", ctypes.c_int)]


@functools.cache
def _hip():
    hip = ctypes.CDLL("libamdhip64.so")
    ptr, size, flags = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulonglong
    out = ctypes.POINTER(ctypes.c_void_p)
    signatures = {
        "hipMemCreate": [out, size, ptr, flags],
        "hipMemExportToShareableHandle": [ptr, ptr, ctypes.c_int, flags],
        "hipMemImportFromShareableHandle": [out, ptr, ctypes.c_int],
        "hipMemRelease": [ptr],
        "hipMemAddressReserve": [out, size, size, ptr, flags],
        "hipMemAddressFree": [ptr, size],
        "hipMemMap": [ptr, size, size, ptr, flags],
        "hipMemUnmap": [ptr, size],
        "hipMemSetAccess": [ptr, size, ptr, size],
        "hipMemGetAllocationGranularity": [ctypes.POINTER(size), ptr, ctypes.c_int],
    }
    for name, argtypes in signatures.items():
        getattr(hip, name).argtypes = argtypes
        getattr(hip, name).restype = ctypes.c_int
    hip.hipGetErrorName.argtypes = [ctypes.c_int]
    hip.hipGetErrorName.restype = ctypes.c_char_p
    hip.hipGetLastError.argtypes = []
    hip.hipGetLastError.restype = ctypes.c_int
    return hip


def _try_call(name: str, *args) -> int:
    """Calls a HIP function and returns its error, clearing it: a failed hipMem*
    call otherwise fails the next torch launch on this thread."""
    if error := getattr(_hip(), name)(*args):
        _hip().hipGetLastError()
    return error


def _call(name: str, *args) -> None:
    if error := _try_call(name, *args):
        raise RuntimeError(f"{name} failed: {_hip().hipGetErrorName(error).decode()}")


def chunk_ranges(padded_bytes: int) -> list[tuple[int, int]]:
    return [
        (offset, min(CHUNK_BYTES, padded_bytes - offset))
        for offset in range(0, padded_bytes, CHUNK_BYTES)
    ]


@functools.cache
def _device_numa_node(device: int) -> int:
    # The device's node from its PCI address. The platform's list of every
    # visible device's node fails when a DP rank is assigned one device of
    # several visible ones (`--device-ids`). Cached: that list initializes
    # and shuts down amdsmi.
    try:
        props = torch.cuda.get_device_properties(device)
        bdf = (
            f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:"
            f"{props.pci_device_id:02x}.0"
        )
        with open(f"/sys/bus/pci/devices/{bdf}/numa_node") as f:
            node = int(f.read())
        if node >= 0:
            return node
    except (AttributeError, OSError, ValueError):
        pass
    nodes = current_platform.get_all_device_numa_nodes()
    if nodes is None:
        raise RuntimeError("the GPU's NUMA node is unknown")
    return nodes[device]


def _gpu_numa_node() -> int:
    return _device_numa_node(torch.accelerator.current_device_index())


def _host_allocation_prop(numa_node: int) -> _AllocationProp:
    return _AllocationProp(
        type=_PINNED,
        requestedHandleTypes=_POSIX_FD,
        location=_Location(_LOCATION_HOST_NUMA, numa_node),
    )


@functools.cache
def _page_bytes() -> int:
    """The recommended host allocation granularity, which sets the GPU page size."""
    granularity = ctypes.c_size_t()
    prop = _host_allocation_prop(_gpu_numa_node())
    _call(
        "hipMemGetAllocationGranularity",
        ctypes.byref(granularity),
        ctypes.byref(prop),
        _GRANULARITY_RECOMMENDED,
    )
    return granularity.value


def _create_chunk(length: int, numa_node: int) -> ctypes.c_void_p:
    prop = _host_allocation_prop(numa_node)
    handle = ctypes.c_void_p()
    _call("hipMemCreate", ctypes.byref(handle), length, ctypes.byref(prop), 0)
    return handle


def _export_fd(handle: ctypes.c_void_p) -> int:
    fd = ctypes.c_int(-1)
    _call("hipMemExportToShareableHandle", ctypes.byref(fd), handle, _POSIX_FD, 0)
    return fd.value


def release(handles: list) -> None:
    for handle in handles:
        _try_call("hipMemRelease", handle)


def close(fds: list[int]) -> None:
    for fd in fds:
        os.close(fd)


@functools.cache
def host_memory_unavailable_reason() -> str | None:
    """Why HIP host allocations cannot export POSIX FDs that the CPU can map,
    or None if they can."""
    try:
        page_bytes = _page_bytes()
        handle = _create_chunk(page_bytes, _gpu_numa_node())
        try:
            fd = _export_fd(handle)
            try:
                mmap.mmap(fd, page_bytes).close()
            finally:
                os.close(fd)
        finally:
            _try_call("hipMemRelease", handle)
    except Exception as exc:
        return str(exc)
    return None


def _check_reserve(numa_node: int, created: int, padded_bytes: int) -> None:
    """HIP may place host memory on another node, so watch the whole host too."""
    node = get_memory_node_info(numa_node)
    host = psutil.virtual_memory()
    for name, available, total in (
        (f"NUMA node {numa_node}", node.available_memory, node.total_memory),
        ("Host memory", host.available, host.total),
    ):
        reserve = total * NUMA_RESERVE_FRACTION
        if available < reserve:
            raise MemoryError(
                f"{name} fell below its {reserve / 2**30:.1f} GiB reserve after "
                f"{created / 2**30:.1f} of {padded_bytes / 2**30:.1f} GiB"
            )


def create_host_memory(num_bytes: int) -> tuple[list, list[int], int]:
    """Allocate host memory on the GPU's NUMA node and export one FD per chunk.

    Returns the handles, the FDs and the padded size.
    """
    numa_node = _gpu_numa_node()
    padded_bytes = round_up(num_bytes, _page_bytes())
    handles: list = []
    fds: list[int] = []
    try:
        for offset, length in chunk_ranges(padded_bytes):
            handles.append(_create_chunk(length, numa_node))
            _check_reserve(numa_node, offset + length, padded_bytes)
        for handle in handles:
            fds.append(_export_fd(handle))
    except BaseException:
        close(fds)
        release(handles)
        raise
    return handles, fds, padded_bytes


def _unmap(
    host_address: int | None,
    gpu_address: int,
    size: int,
    mapped: list[tuple[int, int]],
) -> None:
    for offset, length in mapped:
        _try_call("hipMemUnmap", gpu_address + offset, length)
    _try_call("hipMemAddressFree", gpu_address, size)
    if host_address is not None:
        libc = ctypes.CDLL(None)
        libc.munmap(ctypes.c_void_p(host_address), ctypes.c_size_t(size))


def map_host_memory(
    padded_bytes: int, num_bytes: int, fds: list[int], handles: list
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map host memory on the GPU and the CPU, importing its FDs unless given
    handles.

    Imported handles are appended to `handles`; the caller releases them and
    closes the FDs, since the mappings keep the allocations alive. HIP grants
    no CPU access to imported host allocations, so the CPU maps the dmabuf FDs
    directly. Returns CPU and GPU uint8 views; either keeps the mappings alive.
    """
    device = torch.accelerator.current_device_index()
    size = padded_bytes
    ranges = chunk_ranges(size)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    host_address: int | None = None
    gpu_address: int | None = None
    mapped: list[tuple[int, int]] = []
    try:
        if not handles:
            for fd in fds:
                handle = ctypes.c_void_p()
                _call(
                    "hipMemImportFromShareableHandle",
                    ctypes.byref(handle),
                    ctypes.c_void_p(fd),
                    _POSIX_FD,
                )
                handles.append(handle)
        address = ctypes.c_void_p()
        _call(
            "hipMemAddressReserve", ctypes.byref(address), size, _page_bytes(), None, 0
        )
        gpu_address = address.value
        assert gpu_address is not None
        for (offset, length), handle in zip(ranges, handles):
            _call("hipMemMap", gpu_address + offset, length, 0, handle, 0)
            mapped.append((offset, length))
        access = _AccessDesc(_Location(_LOCATION_DEVICE, device), _PROT_READWRITE)
        _call("hipMemSetAccess", gpu_address, size, ctypes.byref(access), 1)

        host_address = libc.mmap(
            None, size, _PROT_NONE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0
        )
        if host_address == ctypes.c_void_p(-1).value:
            host_address = None
            raise OSError(ctypes.get_errno(), "mmap failed")
        for (offset, length), fd in zip(ranges, fds):
            chunk = libc.mmap(
                host_address + offset,
                length,
                mmap.PROT_READ | mmap.PROT_WRITE,
                mmap.MAP_SHARED | _MAP_FIXED,
                fd,
                0,
            )
            if chunk != host_address + offset:
                raise OSError(ctypes.get_errno(), "mmap of a HIP host memory FD failed")
    except BaseException:
        if gpu_address is not None:
            _unmap(host_address, gpu_address, size, mapped)
        raise

    assert host_address is not None and gpu_address is not None
    host_buffer = (ctypes.c_uint8 * num_bytes).from_address(host_address)
    finalizer = weakref.finalize(
        host_buffer, _unmap, host_address, gpu_address, size, mapped
    )
    finalizer.atexit = False  # type: ignore[misc]
    # Torch retains this object, so the GPU view keeps the buffer alive too.
    # Name the device: an index-less "cuda" makes torch copy the buffer.
    gpu_view = torch.as_tensor(
        SimpleNamespace(
            __cuda_array_interface__={
                "shape": (num_bytes,),
                "typestr": "|u1",
                "data": (gpu_address, False),
                "version": 3,
            },
            owner=host_buffer,
        ),
        device=torch.device("cuda", device),
    )
    return torch.frombuffer(host_buffer, dtype=torch.uint8), gpu_view


def alloc_uva_tensors(
    size: int | Sequence[int], dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Zeroed CPU and GPU views of one HIP VMM host allocation, as backing for
    a UVA buffer (VLLM_ROCM_UVA_HIP_VMM).

    Returns None for buffers below UVA_MIN_BYTES, and with a warning when HIP
    VMM host memory is unavailable, so the caller can fall back to pinned
    memory.
    """
    shape = torch.Size([size] if isinstance(size, int) else size)
    num_bytes = shape.numel() * dtype.itemsize
    if num_bytes < UVA_MIN_BYTES:
        return None
    try:
        if reason := host_memory_unavailable_reason():
            raise RuntimeError(reason)
        handles, fds, padded_bytes = create_host_memory(num_bytes)
        try:
            cpu, gpu = map_host_memory(padded_bytes, num_bytes, fds, handles)
        finally:
            # The mappings keep the allocation alive.
            close(fds)
            release(handles)
    except Exception as exc:
        logger.warning_once(
            "UVA buffers cannot use HIP VMM host memory (%s); using pinned memory.",
            exc,
        )
        return None
    cpu.zero_()
    return cpu.view(dtype).view(shape), gpu.view(dtype).view(shape)
