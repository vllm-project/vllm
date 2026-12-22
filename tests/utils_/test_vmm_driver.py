# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm.utils.vmm_driver import (
    FABRIC_HANDLE_SIZE,
    MEM_HANDLE_TYPE_FABRIC,
    MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
    CudaVmmDriver,
    VmmDriver,
    _find_loaded_library,
    get_vmm_driver,
    imex_channel_available,
)

_CUDART = "/usr/lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12"
_MAPS = [
    f"7f00-7f01 r-xp 00000000 08:01 1 {_CUDART}",
    "7f02-7f03 r-xp 00000000 08:01 2 [heap]",
    "7f04-7f05 r-xp 00000000 08:01 3 /usr/lib64/libcuda.so.580.65.06",
    "7f06-7f07 r-xp 00000000 08:01 4 /usr/lib64/libcuda.so.1",
]


def test_find_loaded_library_matches_the_file_name_not_a_substring():
    """Torch maps libcudart before the driver; the driver lookup must not pick
    it (its symbols differ), nor match a path component."""
    assert _find_loaded_library("libcuda", _MAPS) == "/usr/lib64/libcuda.so.580.65.06"
    assert _find_loaded_library("libcudart", _MAPS) == _CUDART
    assert _find_loaded_library("libamdhip64", _MAPS) is None
    assert _find_loaded_library("libcuda", ["garbage"]) is None


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA driver context handling",
)
def test_cuda_driver_context_usable_before_torch_initializes_the_device():
    """The VMM probe may run before torch touches the device; the driver must
    initialize itself rather than fail with a bare 'not initialized' error."""
    script = """
from vllm.utils.vmm_driver import get_vmm_driver
driver = get_vmm_driver()
driver.ensure_context(0)
driver.ensure_context(0)
print(driver.granularity(0))
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert int(result.stdout.strip().splitlines()[-1]) > 0


class _SetAccessModel:
    """Models HIP's set-access size check over a reservation's allocations,
    kept in list_order (the runtime's internal order, which callers do not
    control)."""

    granule = 4096

    def __init__(self, fixed: bool, reverse_list_order: bool) -> None:
        self.fixed = fixed
        self.reverse = reverse_list_order
        self.chunks: list[tuple[int, int]] = []
        self.live: set[str] = set()

    def granularity(self, device_index: int) -> int:
        return self.granule

    def reserve(self, size: int) -> int:
        self.live.add("reservation")
        return 1 << 20

    def free_reserved(self, ptr: int, size: int) -> None:
        self.live.discard("reservation")

    def create(self, size: int, device_index: int) -> int:
        self.live.add(f"handle{size}")
        return size

    def release(self, handle: int) -> None:
        self.live.discard(f"handle{handle}")

    def map(self, ptr: int, size: int, handle: int) -> None:
        self.chunks.append((ptr, size))

    def unmap(self, ptr: int, size: int) -> None:
        self.chunks.remove((ptr, size))

    def set_access(self, ptr: int, size: int, device_index: int) -> None:
        if self.fixed:
            start = [p for p, _ in self.chunks].index(ptr)
            ordered = sorted(self.chunks)[start:]
        else:
            ordered = self.chunks[::-1] if self.reverse else list(self.chunks)
        covered = 0
        for _, chunk_size in ordered:
            covered += chunk_size
            if covered >= size:
                break
        if covered != size:
            raise RuntimeError("GPU driver error 1: invalid argument")


@pytest.mark.parametrize("reverse_list_order", [False, True])
@pytest.mark.parametrize("fixed", [False, True])
def test_set_access_probe_detects_the_hip_defect(fixed, reverse_list_order):
    """The probe flags runtimes that count a reservation's allocations from the
    first in their list (ROCm/rocm-systems#2516) whatever that list's order,
    passes fixed ones, and frees everything it maps either way."""
    from vllm.utils.vmm_driver import _set_access_fails_within_reservation

    model = _SetAccessModel(fixed, reverse_list_order)
    assert _set_access_fails_within_reservation(model, 0) is (not fixed)
    assert model.chunks == []
    assert model.live == set()


def test_driver_prefers_the_library_already_loaded(monkeypatch):
    """A ROCm torch wheel bundles its own HIP runtime; loading another copy by
    name would put two runtimes in the process, so the mapped one wins."""
    from types import SimpleNamespace

    from vllm.utils import vmm_driver

    opened: list[str] = []

    def fake_cdll(name: str) -> str:
        opened.append(name)
        return name

    monkeypatch.setattr(vmm_driver.ctypes, "CDLL", fake_cdll)
    driver = SimpleNamespace(
        _lib_search_name="libamdhip64",
        _lib_candidates=("libamdhip64.so.7", "libamdhip64.so"),
    )
    bundled = "/venv/lib/python3.12/site-packages/torch/lib/libamdhip64.so.7"
    monkeypatch.setattr(vmm_driver, "_find_loaded_library", lambda name: bundled)
    assert vmm_driver.VmmDriver._load_library(driver) == bundled

    monkeypatch.setattr(vmm_driver, "_find_loaded_library", lambda name: None)
    opened.clear()
    assert vmm_driver.VmmDriver._load_library(driver) == "libamdhip64.so.7"
    assert opened == ["libamdhip64.so.7"]


_FD = MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
_FABRIC = MEM_HANDLE_TYPE_FABRIC


@pytest.mark.parametrize(
    "device_support, imex_channel, export_handle_types, requested",
    [
        (True, True, 0, _FABRIC),
        (True, False, 0, 0),
        (False, True, 0, 0),
        # POSIX fds are only requested alone: with FABRIC, FABRIC wins.
        (True, True, _FD, _FD),
        (True, True, _FD | _FABRIC, _FABRIC),
        (True, False, _FD | _FABRIC, _FD),
    ],
)
def test_fabric_handle_needs_device_support_and_an_imex_channel(
    monkeypatch, device_support, imex_channel, export_handle_types, requested
):
    driver = CudaVmmDriver.__new__(CudaVmmDriver)
    driver._rdma_capable = {}
    driver._fabric_capable = {}
    monkeypatch.setattr(driver, "_device_attribute", lambda *args: device_support)
    monkeypatch.setattr(
        "vllm.utils.vmm_driver.imex_channel_available", lambda: imex_channel
    )

    prop = driver._make_alloc_prop(0, export_handle_types)
    assert prop.requestedHandleTypes == requested


@pytest.mark.parametrize(
    "first_result, retries",
    [(800, True), (801, True), (2, False)],  # NOT_PERMITTED, NOT_SUPPORTED, OOM
)
@pytest.mark.parametrize(
    "export_handle_types, fallback", [(0, 0), (_FD | _FABRIC, _FD)]
)
def test_create_retries_without_fabric_only_if_fabric_was_the_problem(
    monkeypatch, first_result, retries, export_handle_types, fallback
):
    driver = CudaVmmDriver.__new__(CudaVmmDriver)
    driver._rdma_capable = {}
    driver._fabric_capable = {}
    monkeypatch.setattr(driver, "_device_attribute", lambda *args: True)
    monkeypatch.setattr("vllm.utils.vmm_driver.imex_channel_available", lambda: True)
    monkeypatch.setattr(driver, "error_string", str)
    requested = []

    def fake_create(handle, size, prop, flags):
        requested.append(prop._obj.requestedHandleTypes)
        if requested[-1] == MEM_HANDLE_TYPE_FABRIC:
            return first_result
        handle._obj.value = 7
        return 0

    driver._fns = {"create": fake_create}

    if not retries:
        with pytest.raises(RuntimeError):
            driver.create(4096, 0, export_handle_types)
        assert requested == [_FABRIC]
        return

    assert driver.create(4096, 0, export_handle_types) == 7
    assert requested == [_FABRIC, fallback]
    # Later allocations skip the rejected request.
    assert driver.create(4096, 0, export_handle_types) == 7
    assert requested == [_FABRIC, fallback, fallback]


def test_imex_channel_available_needs_a_channel_that_opens(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "vllm.utils.vmm_driver._IMEX_CHANNELS", str(tmp_path / "channel*")
    )
    assert not imex_channel_available()

    # A dangling symlink stands in for a file the process cannot open.
    (tmp_path / "channel0").symlink_to(tmp_path / "missing")
    assert not imex_channel_available()

    (tmp_path / "channel1").touch()
    assert imex_channel_available()


def test_fabric_driver_methods_and_validation(monkeypatch):
    base = VmmDriver.__new__(VmmDriver)
    assert not base.supports_fabric(0)
    with pytest.raises(RuntimeError, match="not supported"):
        base.export_fabric(1)
    with pytest.raises(RuntimeError, match="not supported"):
        base.import_fabric(b"\x00" * FABRIC_HANDLE_SIZE)
    with pytest.raises(RuntimeError, match="not supported"):
        base.address_range(0x1000)
    with pytest.raises(RuntimeError, match="not supported"):
        base.retain_allocation_handle(0x1000)

    driver = CudaVmmDriver.__new__(CudaVmmDriver)
    driver._rdma_capable = {}
    driver._fabric_capable = {}
    monkeypatch.setattr(driver, "error_string", str)
    raw = bytes(range(FABRIC_HANDLE_SIZE))
    calls: list[tuple[str, int]] = []

    def fake_export(buf, handle, htype, flags):
        assert handle == 42 and htype == MEM_HANDLE_TYPE_FABRIC and flags == 0
        ctypes.memmove(buf, raw, FABRIC_HANDLE_SIZE)
        calls.append(("export", handle))
        return 0

    def fake_import(out_handle, buf, htype):
        assert htype == MEM_HANDLE_TYPE_FABRIC
        assert ctypes.string_at(buf, FABRIC_HANDLE_SIZE) == raw
        out_handle._obj.value = 99
        calls.append(("import", 99))
        return 0

    def fake_addr_range(out_base, out_size, ptr):
        assert ptr == 0x200500
        out_base._obj.value = 0x200000
        out_size._obj.value = 2 << 20
        return 0

    def fake_retain(out_handle, ptr):
        assert ptr.value == 0x200000
        out_handle._obj.value = 42
        return 0

    driver._fns = {"export": fake_export, "import": fake_import}
    driver._lib = SimpleNamespace(
        cuMemGetAddressRange_v2=fake_addr_range,
        cuMemRetainAllocationHandle=fake_retain,
    )

    assert driver.export_fabric(42) == raw
    assert driver.import_fabric(raw) == 99
    assert calls == [("export", 42), ("import", 99)]
    assert driver.address_range(0x200500) == (0x200000, 2 << 20)
    assert driver.retain_allocation_handle(0x200000) == 42
    with pytest.raises(ValueError, match="64-byte"):
        driver.import_fabric(b"short")


def test_vmm_allocation_fabric_fallback_and_alignment(monkeypatch):
    from vllm.preload.ipc_backends import vmm_ipc

    r_fd, w_fd = os.pipe()
    fabric = [True]
    created: list[int] = []
    released: list[int] = []
    noop = lambda *args, **kwargs: None  # noqa: E731

    def fake_create(size, dev, htype=0):
        created.append(htype)
        if htype == MEM_HANDLE_TYPE_FABRIC:
            fabric[0] = False
            return 101
        return 202

    drv = SimpleNamespace(
        ensure_context=noop,
        supports_fabric=lambda dev: fabric[0],
        granularity=lambda dev, htype=0: 4096,
        create=fake_create,
        release=released.append,
        reserve=lambda size: 0x10000,
        free_reserved=noop,
        map=noop,
        unmap=noop,
        set_access=noop,
        export_fd=lambda h: os.dup(r_fd),
        import_fabric=lambda h: 303,
    )
    monkeypatch.setattr(vmm_ipc, "get_vmm_driver", lambda: drv)
    monkeypatch.setattr(torch.accelerator, "synchronize", noop)
    try:
        alloc = vmm_ipc.VmmAllocation(1024, 0)
        assert created == [
            MEM_HANDLE_TYPE_FABRIC,
            MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
        ]
        assert (
            released == [101] and alloc.fabric_handle is None and alloc.fd is not None
        )
        alloc.close()
        assert 202 in released

        with pytest.raises(ValueError, match="multiple of granularity"):
            vmm_ipc.VmmAllocation(100, 0, fabric_handle=b"\x01" * FABRIC_HANDLE_SIZE)
        with pytest.raises(ValueError, match="exactly one"):
            vmm_ipc.VmmStorage(None, 4096)
    finally:
        os.close(r_fd)
        os.close(w_fd)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA VMM FABRIC handle support with IMEX channel required",
)
def test_live_fabric_export_import_roundtrip():
    from contextlib import ExitStack

    from vllm.preload.ipc_backends import vmm_ipc

    driver = get_vmm_driver()
    if not driver.supports_fabric(0):
        pytest.skip("CUDA VMM FABRIC handle support with IMEX channel required")
    payload = torch.arange(1024, dtype=torch.int32, device="cuda:0").view(torch.uint8)
    with ExitStack() as stack:
        alloc = vmm_ipc.VmmAllocation(payload.numel(), 0)
        stack.callback(alloc.close)
        assert alloc.fabric_handle is not None and alloc.fd is None
        assert len(alloc.fabric_handle) == FABRIC_HANDLE_SIZE
        buf = alloc.tensor()
        buf[: payload.numel()].copy_(payload)
        torch.accelerator.synchronize(0)

        base, size = driver.address_range(alloc.ptr + 128)
        assert base == alloc.ptr and size == alloc.size
        retained = driver.retain_allocation_handle(base)
        try:
            assert len(driver.export_fabric(retained)) == FABRIC_HANDLE_SIZE
        finally:
            driver.release(retained)

        cache: dict = {}
        entry = vmm_ipc.VmmStorage(
            None, alloc.size, 0, fabric_handle=alloc.fabric_handle
        )
        rebuilt = entry.rebuild(0, cache)
        assert rebuilt.owner is entry.rebuild(0, cache).owner
        assert isinstance(rebuilt.owner, vmm_ipc.VmmAllocation)
        stack.callback(rebuilt.owner.close)
        view = torch.empty(0, dtype=torch.uint8, device="cuda:0").set_(
            rebuilt.storage, 0, (payload.numel(),), (1,)
        )
        assert torch.equal(view, payload)

        if torch.accelerator.device_count() >= 2:
            with torch.accelerator.device_index(1):
                imported = vmm_ipc.VmmAllocation(
                    alloc.size, 1, fabric_handle=alloc.fabric_handle
                )
                stack.callback(imported.close)
                dst = torch.empty(payload.numel(), dtype=torch.uint8, device="cuda:1")
                dst.copy_(imported.tensor()[: payload.numel()], non_blocking=True)
                torch.accelerator.synchronize(1)
                assert torch.equal(dst.cpu(), payload.cpu())
