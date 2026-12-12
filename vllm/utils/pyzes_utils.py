# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

try:
    import pyzes
except Exception:
    pyzes = None

_ZES_DEVICE_PROPERTY_FLAG_INTEGRATED = 1 << 0
_PCI_ADDR_SORT_SENTINEL = (0xFFFFFFFF, 0xFF, 0xFF, 0xFF)


@dataclass(frozen=True)
class ZesGpuInfo:
    handle: Any
    is_integrated: bool
    num_subdevices: int
    pci_address: tuple[int, int, int, int] | None

    @property
    def pci_bdf(self) -> str | None:
        if self.pci_address is None:
            return None
        domain, bus, device, function = self.pci_address
        return f"{domain:04x}:{bus:02x}:{device:02x}.{function:x}"


@dataclass(frozen=True)
class ZesDeviceEntry:
    handle: Any
    subdevice_id: int | None
    is_integrated: bool


def _decode_c_str(raw: bytes | str) -> str:
    if isinstance(raw, bytes):
        return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
    return raw.strip()


def _make_struct(struct_cls: Any, stype: Any, p_next: Any = None) -> Any:
    obj = struct_cls()
    obj.stype = stype
    obj.pNext = p_next
    return obj


def _enum_items(
    enum_fn: Callable[..., int],
    item_type: Any,
    *args: Any,
    init_item: Callable[[Any], None] | None = None,
) -> list[Any]:
    """Run Level Zero's two-call count-then-fill enumeration pattern."""
    assert pyzes is not None
    count = ctypes.c_uint32(0)
    if (
        enum_fn(*args, ctypes.byref(count), None) != pyzes.ZE_RESULT_SUCCESS
        or count.value == 0
    ):
        return []
    items = (item_type * count.value)()
    if init_item is not None:
        for item in items:
            init_item(item)
    if enum_fn(*args, ctypes.byref(count), items) != pyzes.ZE_RESULT_SUCCESS:
        return []
    return list(items[: count.value])


def is_zes_available() -> bool:
    """Return True if pyzes is installed and at least one Sysman driver is found."""
    if pyzes is None:
        return False
    try:
        if pyzes.zesInit(0) != pyzes.ZE_RESULT_SUCCESS:
            return False
        driver_count = ctypes.c_uint32(0)
        return (
            pyzes.zesDriverGet(ctypes.byref(driver_count), None)
            == pyzes.ZE_RESULT_SUCCESS
            and driver_count.value > 0
        )
    except Exception:
        return False


def get_drivers() -> list[Any]:
    assert pyzes is not None
    return _enum_items(pyzes.zesDriverGet, pyzes.zes_driver_handle_t)


def get_device_properties(handle: Any) -> Any:
    assert pyzes is not None
    props = _make_struct(
        pyzes.zes_device_properties_t,
        pyzes.ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES,
    )
    if (
        pyzes.zesDeviceGetProperties(handle, ctypes.byref(props))
        != pyzes.ZE_RESULT_SUCCESS
    ):
        raise RuntimeError("zesDeviceGetProperties failed")
    return props


def get_pci_address(handle: Any) -> tuple[int, int, int, int] | None:
    assert pyzes is not None
    pci_props = _make_struct(
        pyzes.zes_pci_properties_t,
        pyzes.ZES_STRUCTURE_TYPE_PCI_PROPERTIES,
    )
    if (
        pyzes.zesDevicePciGetProperties(handle, ctypes.byref(pci_props))
        != pyzes.ZE_RESULT_SUCCESS
    ):
        return None
    addr = pci_props.address
    return (int(addr.domain), int(addr.bus), int(addr.device), int(addr.function))


def get_pci_bdf(handle: Any) -> str | None:
    addr = get_pci_address(handle)
    if addr is None:
        return None
    domain, bus, device, function = addr
    return f"{domain:04x}:{bus:02x}:{device:02x}.{function:x}"


def get_subdevice_properties(handle: Any) -> list[Any]:
    zes = pyzes
    assert zes is not None

    def _init_subdevice_prop(prop: Any) -> None:
        prop.stype = zes.ZES_STRUCTURE_TYPE_SUBDEVICE_EXP_PROPERTIES
        prop.pNext = None

    return _enum_items(
        zes.zesDeviceGetSubDevicePropertiesExp,
        zes.zes_subdevice_exp_properties_t,
        handle,
        init_item=_init_subdevice_prop,
    )


def get_gpu_devices() -> list[ZesGpuInfo]:
    """Enumerate physical GPU devices sorted in core Level Zero PCI BDF order."""
    assert pyzes is not None
    gpus: list[ZesGpuInfo] = []
    for driver in get_drivers():
        for dev in _enum_items(pyzes.zesDeviceGet, pyzes.zes_device_handle_t, driver):
            ext_props = _make_struct(
                pyzes.zes_device_ext_properties_t,
                pyzes.ZES_STRUCTURE_TYPE_DEVICE_EXT_PROPERTIES,
            )
            props = _make_struct(
                pyzes.zes_device_properties_t,
                pyzes.ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES,
                p_next=ctypes.cast(ctypes.pointer(ext_props), ctypes.c_void_p),
            )
            if (
                pyzes.zesDeviceGetProperties(dev, ctypes.byref(props))
                != pyzes.ZE_RESULT_SUCCESS
            ):
                continue
            if props.core.type != pyzes.ZE_DEVICE_TYPE_GPU:
                continue
            is_integrated = bool(
                (ext_props.flags | props.core.flags)
                & _ZES_DEVICE_PROPERTY_FLAG_INTEGRATED
            )
            gpus.append(
                ZesGpuInfo(
                    handle=dev,
                    is_integrated=is_integrated,
                    num_subdevices=int(props.numSubdevices),
                    pci_address=get_pci_address(dev),
                )
            )

    # Match NEO::ExecutionEnvironment::comparePciIdBusNumber:
    # discrete GPUs before integrated GPUs unless ZE_ENABLE_PCI_ID_DEVICE_ORDER
    # is enabled, then ascending PCI (domain, bus, device, function).
    pci_order_env = os.environ.get("ZE_ENABLE_PCI_ID_DEVICE_ORDER", "").strip()
    if pci_order_env not in ("", "0", "false", "False", "FALSE"):
        gpus.sort(key=lambda g: g.pci_address or _PCI_ADDR_SORT_SENTINEL)
    else:
        gpus.sort(
            key=lambda g: (g.is_integrated, g.pci_address or _PCI_ADDR_SORT_SENTINEL)
        )
    return gpus


def get_physical_devices(
    root_gpus: list[ZesGpuInfo] | None = None,
) -> list[ZesDeviceEntry]:
    """Enumerate physical (handle, subdevice_id, is_integrated) device entries."""
    if root_gpus is None:
        root_gpus = get_gpu_devices()
    hierarchy = os.environ.get("ZE_FLAT_DEVICE_HIERARCHY", "").upper()
    if hierarchy == "COMPOSITE":
        return [ZesDeviceEntry(g.handle, None, g.is_integrated) for g in root_gpus]

    devices: list[ZesDeviceEntry] = []
    for gpu in root_gpus:
        if not gpu.is_integrated and gpu.num_subdevices > 0:
            sub_props = get_subdevice_properties(gpu.handle)
            if sub_props:
                for p in sub_props:
                    devices.append(
                        ZesDeviceEntry(
                            gpu.handle, int(p.subdeviceId), gpu.is_integrated
                        )
                    )
            else:
                for sub_id in range(gpu.num_subdevices):
                    devices.append(
                        ZesDeviceEntry(gpu.handle, sub_id, gpu.is_integrated)
                    )
        else:
            devices.append(ZesDeviceEntry(gpu.handle, None, gpu.is_integrated))
    return devices


def find_device_index_by_uuid(
    uuid_str: str, root_gpus: list[ZesGpuInfo] | None = None
) -> int:
    assert pyzes is not None
    raw_uuid = uuid.UUID(uuid_str).bytes
    zes_uuid = pyzes.zes_uuid_t()
    for i, b in enumerate(raw_uuid):
        zes_uuid.id[i] = b

    if root_gpus is None:
        root_gpus = get_gpu_devices()
    handle_ptrs = [ctypes.cast(g.handle, ctypes.c_void_p).value for g in root_gpus]
    for driver in get_drivers():
        dev_handle = pyzes.zes_device_handle_t()
        on_subdevice = pyzes.ze_bool_t(0)
        subdevice_id = ctypes.c_uint32(0)
        res = pyzes.zesDriverGetDeviceByUuidExp(
            driver,
            zes_uuid,
            ctypes.byref(dev_handle),
            ctypes.byref(on_subdevice),
            ctypes.byref(subdevice_id),
        )
        if res == pyzes.ZE_RESULT_SUCCESS:
            ptr = ctypes.cast(dev_handle, ctypes.c_void_p).value
            if ptr in handle_ptrs:
                return handle_ptrs.index(ptr)
    raise ValueError(f"Could not resolve XPU device_id {uuid_str!r} via pyzes")


def get_device_name(handle: Any) -> str:
    props = get_device_properties(handle)
    return _decode_c_str(props.core.name) or _decode_c_str(props.modelName)


def get_device_uuid(handle: Any, subdevice_id: int | None = None) -> str:
    if subdevice_id is not None:
        for prop in get_subdevice_properties(handle):
            if prop.subdeviceId == subdevice_id:
                return str(uuid.UUID(bytes=bytes(prop.uuid.id)))

    props = get_device_properties(handle)
    return str(uuid.UUID(bytes=bytes(props.core.uuid.id)))


def get_device_total_memory(handle: Any, subdevice_id: int | None = None) -> int | None:
    assert pyzes is not None
    mem_handles = _enum_items(
        pyzes.zesDeviceEnumMemoryModules, pyzes.zes_mem_handle_t, handle
    )
    if not mem_handles:
        return None

    total_bytes = 0
    for mem_handle in mem_handles:
        mem_props = _make_struct(
            pyzes.zes_mem_properties_t,
            pyzes.ZES_STRUCTURE_TYPE_MEM_PROPERTIES,
        )
        if (
            pyzes.zesMemoryGetProperties(mem_handle, ctypes.byref(mem_props))
            != pyzes.ZE_RESULT_SUCCESS
        ):
            continue
        if mem_props.location != pyzes.ZES_MEM_LOC_DEVICE:
            continue
        if (
            subdevice_id is not None
            and mem_props.onSubdevice
            and mem_props.subdeviceId != subdevice_id
        ):
            continue

        mem_state = _make_struct(
            pyzes.zes_mem_state_t,
            pyzes.ZES_STRUCTURE_TYPE_MEM_STATE,
        )
        if (
            pyzes.zesMemoryGetState(mem_handle, ctypes.byref(mem_state))
            == pyzes.ZE_RESULT_SUCCESS
            and mem_state.size > 0
        ):
            total_bytes += int(mem_state.size)
        elif mem_props.physicalSize > 0:
            total_bytes += int(mem_props.physicalSize)

    return total_bytes if total_bytes > 0 else None


def get_device_compute_units(handle: Any) -> int | None:
    core = get_device_properties(handle).core
    eus = (
        int(core.numSlices)
        * int(core.numSubslicesPerSlice)
        * int(core.numEUsPerSubslice)
    )
    return eus if eus > 0 else None
