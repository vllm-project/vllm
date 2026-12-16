# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ctypes bindings for the CUDA (`cuMem*`) and HIP (`hipMem*`) virtual memory
management APIs, and the XPU equivalents from vllm-xpu-kernels, used by
`vllm.utils.extensible_tensor.ExtensibleTensor`.
"""

from __future__ import annotations

import ctypes
import glob
import os
from collections.abc import Iterable
from contextlib import suppress
from functools import cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_SUCCESS = 0
_ERROR_NOT_PERMITTED = 800
_ERROR_NOT_SUPPORTED = 801
_MEM_ALLOCATION_TYPE_PINNED = 1
_MEM_LOCATION_TYPE_DEVICE = 1
_MEM_ALLOC_GRANULARITY_MINIMUM = 0
_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
_MEM_ALLOCATION_COMP_NONE = 0
MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1
_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED = 110
_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED = 128
MEM_HANDLE_TYPE_FABRIC = 0x8
FABRIC_HANDLE_SIZE = 64
_IMEX_CHANNELS = "/dev/nvidia-caps-imex-channels/channel*"

DevicePtr = ctypes.c_ulonglong
MemHandle = ctypes.c_ulonglong
_Context = ctypes.c_void_p


class _MemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _MemAllocFlags(ctypes.Structure):
    _fields_ = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_ubyte * 4),
    ]


class _MemAllocationProp(ctypes.Structure):
    # CUmemAllocationProp. hipMemAllocationProp matches it up to allocFlags,
    # whose HIP variant lacks the trailing reserved bytes; the driver never
    # reads past the end of its own layout, so the CUDA shape serves both.
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _MemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", _MemAllocFlags),
    ]


class _MemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _MemLocation), ("flags", ctypes.c_int)]


def imex_channel_available() -> bool:
    """Whether this process can open an IMEX channel, which FABRIC handles take.
    The file alone does not tell: a container's device cgroup can still deny it."""
    for path in glob.glob(_IMEX_CHANNELS):
        with suppress(OSError):
            os.close(os.open(path, os.O_RDONLY))
            return True
    return False


def _find_loaded_library(
    lib_name: str, maps_lines: Iterable[str] | None = None
) -> str | None:
    """Path of the mapped shared object named lib_name (e.g. libcuda),
    matched on the file name so that libcudart does not stand in for it."""
    try:
        if maps_lines is None:
            with open("/proc/self/maps") as f:
                return _find_loaded_library(lib_name, f.readlines())
        for line in maps_lines:
            if "/" not in line:
                continue
            path = line[line.index("/") :].strip()
            if os.path.basename(path).startswith(f"{lib_name}.so"):
                return path
    except (OSError, ValueError):
        return None
    return None


class VmmDriver:
    """Uniform interface over a GPU driver's VMM API.

    Subclasses supply library names and symbols; signatures and structs are
    shared between CUDA and HIP.
    """

    # DLPack device type for tensors viewing driver-mapped memory.
    dlpack_device_type: int
    _lib_candidates: tuple[str, ...]
    _lib_search_name: str
    # Logical name -> library symbol.
    _symbols: dict[str, str]

    def __init__(self) -> None:
        self._lib = self._load_library()
        self._fns: dict[str, Any] = {
            logical: getattr(self._lib, symbol)
            for logical, symbol in self._symbols.items()
        }
        self._configure_signatures()

    def _load_library(self) -> ctypes.CDLL:
        # Prefer the copy already in the process, e.g. the HIP runtime a ROCm
        # torch wheel bundles: loading one by name could add a second runtime.
        if path := _find_loaded_library(self._lib_search_name):
            return ctypes.CDLL(path)
        for name in self._lib_candidates:
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
        raise RuntimeError(
            f"Could not load {self._lib_candidates[0]}. The GPU driver "
            "library is required for VMM-backed tensors."
        )

    def _configure_signatures(self) -> None:
        pointer = ctypes.POINTER
        fns = self._fns
        fns["get_granularity"].argtypes = [
            pointer(ctypes.c_size_t),
            pointer(_MemAllocationProp),
            ctypes.c_int,
        ]
        fns["address_reserve"].argtypes = [
            pointer(DevicePtr),
            ctypes.c_size_t,
            ctypes.c_size_t,
            DevicePtr,
            ctypes.c_ulonglong,
        ]
        fns["create"].argtypes = [
            pointer(MemHandle),
            ctypes.c_size_t,
            pointer(_MemAllocationProp),
            ctypes.c_ulonglong,
        ]
        fns["map"].argtypes = [
            DevicePtr,
            ctypes.c_size_t,
            ctypes.c_size_t,
            MemHandle,
            ctypes.c_ulonglong,
        ]
        fns["set_access"].argtypes = [
            DevicePtr,
            ctypes.c_size_t,
            pointer(_MemAccessDesc),
            ctypes.c_size_t,
        ]
        fns["unmap"].argtypes = [DevicePtr, ctypes.c_size_t]
        fns["release"].argtypes = [MemHandle]
        fns["address_free"].argtypes = [DevicePtr, ctypes.c_size_t]
        fns["export"].argtypes = [
            ctypes.c_void_p,
            MemHandle,
            ctypes.c_int,
            ctypes.c_ulonglong,
        ]
        fns["import"].argtypes = [
            pointer(MemHandle),
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        for fn in fns.values():
            fn.restype = ctypes.c_int

    def error_string(self, code: int) -> str:
        raise NotImplementedError

    def unusable_runtime_reason(self, device_index: int) -> str | None:
        """Why this driver's runtime cannot back a growable allocation, if so."""
        return None

    def ensure_context(self, device_index: int) -> None:
        """Make sure a driver context for `device_index` is current."""
        raise NotImplementedError

    def uint8_tensor(
        self, ptr: int, num_bytes: int, device_index: int
    ) -> torch.Tensor | None:
        """Uint8 tensor over mapped memory, or None to wrap it through DLPack."""
        return None

    def _check(self, result: int) -> None:
        if result == _SUCCESS:
            return
        raise RuntimeError(f"GPU driver error {result}: {self.error_string(result)}")

    def _make_alloc_prop(
        self, device_index: int, export_handle_types: int = 0
    ) -> _MemAllocationProp:
        prop = _MemAllocationProp()
        prop.type = _MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = _MEM_LOCATION_TYPE_DEVICE
        prop.location.id = device_index
        prop.allocFlags.compressionType = _MEM_ALLOCATION_COMP_NONE
        prop.requestedHandleTypes = (
            export_handle_types & MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        return prop

    def granularity(self, device_index: int, export_handle_types: int = 0) -> int:
        prop = self._make_alloc_prop(device_index, export_handle_types)
        granularity = ctypes.c_size_t()
        self._check(
            self._fns["get_granularity"](
                ctypes.byref(granularity),
                ctypes.byref(prop),
                _MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        )
        return granularity.value

    def reserve(self, size: int) -> int:
        """Reserve a virtual address range and return its base pointer."""
        dptr = DevicePtr()
        self._check(self._fns["address_reserve"](ctypes.byref(dptr), size, 0, 0, 0))
        return dptr.value

    def free_reserved(self, ptr: int, size: int) -> None:
        self._check(self._fns["address_free"](ptr, size))

    def create(self, size: int, device_index: int, export_handle_types: int = 0) -> int:
        """Create a physical memory handle of `size` bytes.

        Args:
            size: Bytes to allocate.
            device_index: Device to allocate on.
            export_handle_types: Handle types other processes import the memory
                through: POSIX file descriptors and/or FABRIC. Both together
                get a FABRIC handle only, where FABRIC is available.

        """
        prop = self._make_alloc_prop(device_index, export_handle_types)
        handle = MemHandle()
        self._check(
            self._fns["create"](ctypes.byref(handle), size, ctypes.byref(prop), 0)
        )
        return handle.value

    def map(self, ptr: int, size: int, handle: int) -> None:
        self._check(self._fns["map"](ptr, size, 0, handle, 0))

    def set_access(self, ptr: int, size: int, device_index: int) -> None:
        desc = _MemAccessDesc()
        desc.location.type = _MEM_LOCATION_TYPE_DEVICE
        desc.location.id = device_index
        desc.flags = _MEM_ACCESS_FLAGS_PROT_READWRITE
        self._check(self._fns["set_access"](ptr, size, ctypes.byref(desc), 1))

    def unmap(self, ptr: int, size: int) -> None:
        self._check(self._fns["unmap"](ptr, size))

    def release(self, handle: int) -> None:
        self._check(self._fns["release"](handle))

    def export_fd(self, handle: int) -> int:
        """Export an allocation as an owned, non-inheritable POSIX descriptor."""
        fd = ctypes.c_int(-1)
        self._check(
            self._fns["export"](
                ctypes.byref(fd), handle, MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0
            )
        )
        try:
            os.set_inheritable(fd.value, False)
        except BaseException:
            os.close(fd.value)
            raise
        return fd.value

    def import_fd(self, fd: int) -> int:
        """Import a POSIX descriptor; the caller still owns and must close it."""
        handle = MemHandle()
        self._check(
            self._fns["import"](
                ctypes.byref(handle),
                ctypes.c_void_p(fd),
                MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
            )
        )
        return handle.value

    def supports_fabric(self, device_index: int) -> bool:
        return False

    def export_fabric(self, handle: int) -> bytes:
        raise RuntimeError("FABRIC handles are not supported by this driver")

    def import_fabric(self, fabric_handle: bytes) -> int:
        raise RuntimeError("FABRIC handles are not supported by this driver")

    def address_range(self, ptr: int) -> tuple[int, int]:
        raise RuntimeError("Address range queries are not supported by this driver")

    def retain_allocation_handle(self, ptr: int) -> int:
        raise RuntimeError(
            "Retaining allocation handles is not supported by this driver"
        )


class CudaVmmDriver(VmmDriver):
    dlpack_device_type = 2  # kDLCUDA
    _lib_candidates = ("libcuda.so.1", "libcuda.so")
    _lib_search_name = "libcuda"
    _symbols = {
        "get_granularity": "cuMemGetAllocationGranularity",
        "address_reserve": "cuMemAddressReserve",
        "create": "cuMemCreate",
        "map": "cuMemMap",
        "set_access": "cuMemSetAccess",
        "unmap": "cuMemUnmap",
        "release": "cuMemRelease",
        "address_free": "cuMemAddressFree",
        "export": "cuMemExportToShareableHandle",
        "import": "cuMemImportFromShareableHandle",
    }

    def __init__(self) -> None:
        super().__init__()
        lib = self._lib
        lib.cuGetErrorString.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.cuGetErrorString.restype = ctypes.c_int
        lib.cuInit.argtypes = [ctypes.c_uint]
        lib.cuInit.restype = ctypes.c_int
        lib.cuCtxGetCurrent.argtypes = [ctypes.POINTER(_Context)]
        lib.cuCtxGetCurrent.restype = ctypes.c_int
        lib.cuCtxGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        lib.cuCtxGetDevice.restype = ctypes.c_int
        lib.cuDevicePrimaryCtxRetain.argtypes = [
            ctypes.POINTER(_Context),
            ctypes.c_int,
        ]
        lib.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
        lib.cuCtxSetCurrent.argtypes = [_Context]
        lib.cuCtxSetCurrent.restype = ctypes.c_int
        lib.cuDeviceGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.cuDeviceGetAttribute.restype = ctypes.c_int
        lib.cuMemGetAddressRange_v2.argtypes = [
            ctypes.POINTER(DevicePtr),
            ctypes.POINTER(ctypes.c_size_t),
            DevicePtr,
        ]
        lib.cuMemGetAddressRange_v2.restype = ctypes.c_int
        lib.cuMemRetainAllocationHandle.argtypes = [
            ctypes.POINTER(MemHandle),
            ctypes.c_void_p,
        ]
        lib.cuMemRetainAllocationHandle.restype = ctypes.c_int
        self._rdma_capable: dict[int, bool] = {}
        self._fabric_capable: dict[int, bool] = {}

    def _device_attribute(self, attribute: int, device_index: int) -> bool:
        if self._lib.cuInit(0) != _SUCCESS:
            return False
        flag = ctypes.c_int()
        result = self._lib.cuDeviceGetAttribute(
            ctypes.byref(flag), attribute, device_index
        )
        return result == _SUCCESS and bool(flag.value)

    def supports_gpudirect_rdma_with_vmm(self, device_index: int) -> bool:
        """Return whether the device supports GPUDirect RDMA on VMM allocations."""
        if (capable := self._rdma_capable.get(device_index)) is None:
            capable = self._device_attribute(
                _DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, device_index
            )
            self._rdma_capable[device_index] = capable
        return capable

    def supports_fabric(self, device_index: int) -> bool:
        """Return whether `device_index` can create/export CUDA FABRIC handles."""
        if (fabric := self._fabric_capable.get(device_index)) is None:
            fabric = (
                self._device_attribute(
                    _DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, device_index
                )
                and imex_channel_available()
            )
            self._fabric_capable[device_index] = fabric
        return fabric

    def export_fabric(self, handle: int) -> bytes:
        buf = (ctypes.c_ubyte * FABRIC_HANDLE_SIZE)()
        self._check(
            self._fns["export"](ctypes.byref(buf), handle, MEM_HANDLE_TYPE_FABRIC, 0)
        )
        return bytes(buf)

    def import_fabric(self, fabric_handle: bytes) -> int:
        view = memoryview(fabric_handle)
        if view.nbytes != FABRIC_HANDLE_SIZE:
            raise ValueError(
                f"Expected {FABRIC_HANDLE_SIZE}-byte fabric handle, got {view.nbytes}"
            )
        buf = (ctypes.c_ubyte * FABRIC_HANDLE_SIZE).from_buffer_copy(view)
        handle = MemHandle()
        self._check(
            self._fns["import"](
                ctypes.byref(handle), ctypes.byref(buf), MEM_HANDLE_TYPE_FABRIC
            )
        )
        return handle.value

    def address_range(self, ptr: int) -> tuple[int, int]:
        base = DevicePtr()
        size = ctypes.c_size_t()
        self._check(
            self._lib.cuMemGetAddressRange_v2(
                ctypes.byref(base), ctypes.byref(size), ptr
            )
        )
        return base.value, size.value

    def retain_allocation_handle(self, ptr: int) -> int:
        handle = MemHandle()
        self._check(
            self._lib.cuMemRetainAllocationHandle(
                ctypes.byref(handle), ctypes.c_void_p(ptr)
            )
        )
        return handle.value

    def _make_alloc_prop(
        self, device_index: int, export_handle_types: int = 0
    ) -> _MemAllocationProp:
        # Request GPUDirect RDMA support where available, as the sleep-mode
        # allocator does: without it, KV connectors cannot register the
        # memory with RDMA NICs (ibv_reg_mr fails with EFAULT).
        prop = super()._make_alloc_prop(device_index, export_handle_types)
        prop.allocFlags.gpuDirectRDMACapable = int(
            self.supports_gpudirect_rdma_with_vmm(device_index)
        )
        # UCX's cuda_ipc can only map driver-mapped memory through a FABRIC handle.
        fabric = self.supports_fabric(device_index)
        # POSIX file descriptors with FABRIC are unverified, so they are only
        # requested alone: importers that take fds (LMCache) also take FABRIC.
        if fabric and export_handle_types != MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR:
            if export_handle_types & MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR:
                logger.warning_once(
                    "KV connectors import the KV cache through both POSIX file "
                    "descriptors (e.g. LMCacheMPConnector with "
                    "lmcache.mp.use_vmm_api) and FABRIC handles (e.g. NIXL). It "
                    "gets a FABRIC handle only, which the LMCache server then "
                    "imports instead: not verified yet, and it needs an IMEX "
                    "channel in the server's process."
                )
            prop.requestedHandleTypes = MEM_HANDLE_TYPE_FABRIC
        return prop

    def create(self, size: int, device_index: int, export_handle_types: int = 0) -> int:
        prop = self._make_alloc_prop(device_index, export_handle_types)
        handle = MemHandle()
        result = self._fns["create"](ctypes.byref(handle), size, ctypes.byref(prop), 0)
        # Device support and an open channel do not guarantee a FABRIC allocation.
        if prop.requestedHandleTypes == MEM_HANDLE_TYPE_FABRIC and result in (
            _ERROR_NOT_PERMITTED,
            _ERROR_NOT_SUPPORTED,
        ):
            logger.warning(
                "Device %d cannot allocate with a FABRIC handle (%s); allocating "
                "without one. With the extensible KV cache, NIXL then loses NVLink "
                "and falls back to RDMA or TCP.",
                device_index,
                self.error_string(result),
            )
            self._fabric_capable[device_index] = False
            return super().create(size, device_index, export_handle_types)
        self._check(result)
        return handle.value

    def error_string(self, code: int) -> str:
        msg = ctypes.c_char_p()
        self._lib.cuGetErrorString(code, ctypes.byref(msg))
        return msg.value.decode() if msg.value else "unknown error"

    def ensure_context(self, device_index: int) -> None:
        """Make the primary context of device_index current, as torch does
        for the device it runs on; usable before torch has touched the device."""
        lib = self._lib
        self._check(lib.cuInit(0))
        pctx = _Context()
        self._check(lib.cuCtxGetCurrent(ctypes.byref(pctx)))
        if pctx.value:
            device = ctypes.c_int()
            self._check(lib.cuCtxGetDevice(ctypes.byref(device)))
            if device.value == device_index:
                return
        self._check(lib.cuDevicePrimaryCtxRetain(ctypes.byref(pctx), device_index))
        self._check(lib.cuCtxSetCurrent(pctx))


class HipVmmDriver(VmmDriver):
    """HIP mirrors the CUDA VMM API with identical signatures, structs and constants."""

    dlpack_device_type = 10  # kDLROCM
    _lib_candidates = (
        "libamdhip64.so.7",
        "libamdhip64.so",
        "libamdhip64.so.6",
        "libamdhip64.so.5",
    )
    _lib_search_name = "libamdhip64"
    _symbols = {
        "get_granularity": "hipMemGetAllocationGranularity",
        "address_reserve": "hipMemAddressReserve",
        "create": "hipMemCreate",
        "map": "hipMemMap",
        "set_access": "hipMemSetAccess",
        "unmap": "hipMemUnmap",
        "release": "hipMemRelease",
        "address_free": "hipMemAddressFree",
        "export": "hipMemExportToShareableHandle",
        "import": "hipMemImportFromShareableHandle",
    }

    def __init__(self) -> None:
        super().__init__()
        lib = self._lib
        lib.hipGetErrorString.argtypes = [ctypes.c_int]
        lib.hipGetErrorString.restype = ctypes.c_char_p
        lib.hipGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        lib.hipGetDevice.restype = ctypes.c_int
        lib.hipSetDevice.argtypes = [ctypes.c_int]
        lib.hipSetDevice.restype = ctypes.c_int
        lib.hipRuntimeGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
        lib.hipRuntimeGetVersion.restype = ctypes.c_int
        lib.hipGetLastError.argtypes = []
        lib.hipGetLastError.restype = ctypes.c_int

    def _check(self, result: int) -> None:
        if result != _SUCCESS:
            # A failed hipMem* call leaves the error sticky for the next
            # torch launch on this thread; reading it clears it.
            self._lib.hipGetLastError()
        super()._check(result)

    def runtime_version(self) -> tuple[int, int]:
        """(major, minor) of the loaded HIP runtime."""
        version = ctypes.c_int()
        self._check(self._lib.hipRuntimeGetVersion(ctypes.byref(version)))
        return divmod(version.value // 100000, 100)

    def unusable_runtime_reason(self, device_index: int) -> str | None:
        if not _set_access_fails_within_reservation(self, device_index):
            return None
        major, minor = self.runtime_version()
        return (
            f"the HIP runtime ({major}.{minor}) rejects hipMemSetAccess for an "
            "allocation that is not the first in its virtual-address "
            "reservation (ROCm/rocm-systems#2516, fixed by "
            "ROCm/rocm-systems#2451 in TheRock 7.12 and later)"
        )

    def error_string(self, code: int) -> str:
        msg = self._lib.hipGetErrorString(code)
        return msg.decode() if msg else "unknown error"

    def ensure_context(self, device_index: int) -> None:
        # The HIP runtime manages contexts implicitly; just make sure the
        # buffer's device is current on this thread.
        device = ctypes.c_int()
        self._check(self._lib.hipGetDevice(ctypes.byref(device)))
        if device.value != device_index:
            self._check(self._lib.hipSetDevice(device_index))


class XpuVmmDriver(VmmDriver):
    """Intel XPU VMM on PyTorch's SYCL context, through vllm-xpu-kernels ops."""

    def __init__(self) -> None:
        import torch
        import vllm_xpu_kernels._C  # noqa
        import vllm_xpu_kernels._xpu_C  # noqa

        self._ops = torch.ops._xpu_C

    def ensure_context(self, device_index: int) -> None:
        # Every device shares PyTorch's SYCL context, which the ops use.
        pass

    def granularity(self, device_index: int, export_handle_types: int = 0) -> int:
        if export_handle_types:
            raise RuntimeError("XPU VMM does not support exportable handle types.")
        return self._ops.vmm_granularity(device_index)

    def reserve(self, size: int) -> int:
        return self._ops.vmm_reserve(size)

    def free_reserved(self, ptr: int, size: int) -> None:
        self._ops.vmm_free_reserved(ptr, size)

    def create(self, size: int, device_index: int, export_handle_types: int = 0) -> int:
        if export_handle_types:
            raise RuntimeError("XPU VMM does not support exportable handle types.")
        return self._ops.vmm_create(size, device_index)

    def map(self, ptr: int, size: int, handle: int) -> None:
        self._ops.vmm_map(ptr, size, handle)

    def set_access(self, ptr: int, size: int, device_index: int) -> None:
        self._ops.vmm_set_access(ptr, size, device_index)

    def unmap(self, ptr: int, size: int) -> None:
        self._ops.vmm_unmap(ptr, size)

    def release(self, handle: int) -> None:
        self._ops.vmm_release(handle)

    def uint8_tensor(self, ptr: int, num_bytes: int, device_index: int) -> torch.Tensor:
        # DLPack cannot be used on XPU: for XPU tensors (DLPack device
        # type kDLOneAPI), torch.from_dlpack infers the device by querying SYCL
        # USM pointer metadata, which rejects VMM virtual addresses.
        return self._ops.vmm_tensor_from_ptr(ptr, num_bytes, device_index)


def _set_access_fails_within_reservation(driver: VmmDriver, device_index: int) -> bool:
    """Whether set-access rejects one of two allocations mapped side by side in
    a reservation, as HIP runtimes before ROCm/rocm-systems#2451 do.

    Those check the requested size against the reservation's allocations
    counted from the first in their list rather than from the target. With
    sizes of one and two granules, one of the two calls fails whichever comes
    first in that list, so the check does not depend on allocation order.
    """
    granularity = driver.granularity(device_index)
    sizes = (granularity, 2 * granularity)
    base = driver.reserve(sum(sizes))
    mapped: list[tuple[int, int, int]] = []
    try:
        ptr = base
        for size in sizes:
            handle = driver.create(size, device_index)
            try:
                driver.map(ptr, size, handle)
            except RuntimeError:
                driver.release(handle)
                raise
            mapped.append((ptr, size, handle))
            ptr += size
        try:
            for ptr, size, _ in mapped:
                driver.set_access(ptr, size, device_index)
        except RuntimeError:
            return True
        return False
    finally:
        for ptr, size, handle in mapped:
            driver.unmap(ptr, size)
            driver.release(handle)
        driver.free_reserved(base, sum(sizes))


@cache
def get_vmm_driver() -> VmmDriver:
    import torch

    from vllm.platforms import current_platform

    if current_platform.is_xpu():
        return XpuVmmDriver()
    if torch.version.hip is not None:
        return HipVmmDriver()
    return CudaVmmDriver()


@cache
def vmm_unavailable_reason(export_handle_types: int = 0) -> str | None:
    """Why VMM cannot be used on the current device, or None if it can.

    Checks library load, entry points, known runtime defects (by probing), and
    one reserve/create/map/set-access/unmap/release round trip of a single
    granule, created with `export_handle_types` (see `VmmDriver.create`).
    Covers WSL2 and non-CUDA/ROCm/XPU builds.
    """
    try:
        import torch

        if not torch.accelerator.is_available():
            return "no CUDA/ROCm/XPU device is available"
        driver = get_vmm_driver()
        device_index = torch.accelerator.current_device_index()
        driver.ensure_context(device_index)
        if reason := driver.unusable_runtime_reason(device_index):
            return reason
        granularity = driver.granularity(device_index)
        ptr = driver.reserve(granularity)
        try:
            handle = driver.create(granularity, device_index, export_handle_types)
            try:
                driver.map(ptr, granularity, handle)
                try:
                    driver.set_access(ptr, granularity, device_index)
                finally:
                    driver.unmap(ptr, granularity)
            finally:
                driver.release(handle)
        finally:
            driver.free_reserved(ptr, granularity)
    except Exception as e:
        return str(e)
    return None
