# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import subprocess
import sys

import pytest
import torch

from vllm.utils.vmm_driver import (
    MEM_HANDLE_TYPE_FABRIC,
    MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
    CudaVmmDriver,
    _find_loaded_library,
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


class _FakeVmmDriver:
    pass


def test_get_vmm_driver_uses_platform_hook(monkeypatch):
    """`get_vmm_driver` instantiates and caches the class returned by
    `Platform.get_vmm_driver_cls()`, and fails when the platform returns None."""
    import vllm.platforms
    from vllm.platforms.interface import Platform, PlatformEnum
    from vllm.utils.vmm_driver import get_vmm_driver

    class _CustomVmmPlatform(Platform):
        _enum = PlatformEnum.OOT
        device_name = "custom"
        device_type = "custom"

        @classmethod
        def get_vmm_driver_cls(cls) -> str | None:
            return f"{__name__}._FakeVmmDriver"

    class _NoVmmPlatform(Platform):
        _enum = PlatformEnum.OOT
        device_name = "novmm"
        device_type = "novmm"

    monkeypatch.setattr(vllm.platforms, "current_platform", _CustomVmmPlatform())
    driver = get_vmm_driver()
    assert isinstance(driver, _FakeVmmDriver)
    assert get_vmm_driver() is driver

    monkeypatch.setattr(vllm.platforms, "current_platform", _NoVmmPlatform())
    with pytest.raises(RuntimeError, match="VMM driver"):
        get_vmm_driver()


def test_extensible_tensor_accelerator_device(monkeypatch):
    """`ExtensibleTensor` accepts the active accelerator (by None, int, str, or
    `torch.device`) and rejects mismatched or non-accelerator devices."""
    from vllm.utils.extensible_tensor import ExtensibleTensor

    monkeypatch.setattr(
        torch.accelerator, "current_accelerator", lambda: torch.device("hpu")
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 2)
    monkeypatch.setattr("vllm.utils.extensible_tensor._VirtualBuffer", lambda *a: None)
    for dev in (None, 2, "hpu", "hpu:2", torch.device("hpu:2")):
        assert ExtensibleTensor(4096, device=dev).device == torch.device("hpu:2")
    for bad in ("cpu", "meta", "cuda:0"):
        with pytest.raises(ValueError, match="hpu"):
            ExtensibleTensor(4096, device=bad)

    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: None)
    with pytest.raises(ValueError, match="accelerator"):
        ExtensibleTensor(4096, device="cpu")


def test_set_device_memory_fraction_uses_platform_hook(monkeypatch):
    """`ExtensibleKVCache.set_torch_memory_limit` delegates through
    `Platform.set_device_memory_fraction()`, allowing out-of-tree platforms to
    override allocator capping without exposing `set_per_process_memory_fraction`
    on a torch device module."""
    from types import SimpleNamespace

    from vllm.platforms.interface import Platform, PlatformEnum
    from vllm.v1.worker import extensible_kv_cache
    from vllm.v1.worker.extensible_kv_cache import ExtensibleKVCache

    calls: list[tuple[float, torch.device | None]] = []

    class _CustomFractionPlatform(Platform):
        _enum = PlatformEnum.OOT
        device_name = "custom"
        device_type = "custom"

        @classmethod
        def set_device_memory_fraction(
            cls, fraction: float, device: torch.device | None = None
        ) -> None:
            calls.append((fraction, device))

    dev = torch.device("cpu")
    monkeypatch.setattr(
        extensible_kv_cache, "current_platform", _CustomFractionPlatform()
    )
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda *args: (0, 100 << 30)
    )
    kv_cache = object.__new__(ExtensibleKVCache)
    kv_cache.buffer = SimpleNamespace(device=dev, free=lambda: None)
    kv_cache.num_committed_blocks = 2
    kv_cache.set_torch_memory_limit(40 << 30)
    kv_cache.free()
    assert calls == [(0.4, dev), (1.0, dev)]
    assert kv_cache.torch_memory_limit is None


def test_set_expandable_segments_unless_env_set(monkeypatch):
    """Runtime allocator toggling flips `expandable_segments`, empties the
    cache before turning it off, and leaves user env pins untouched."""
    from vllm.device_allocator import alloc_conf

    for name in alloc_conf.ALLOC_CONF_ENV_VARS:
        monkeypatch.delenv(name, raising=False)

    events: list[str] = []
    state = {"expandable": False, "conf": "max_split_size_mb:64"}
    monkeypatch.setattr(
        alloc_conf, "expandable_segments_enabled", lambda: state["expandable"]
    )
    monkeypatch.setattr(alloc_conf, "current_alloc_conf", lambda: state["conf"])
    monkeypatch.setattr(
        alloc_conf.torch.accelerator,
        "empty_cache",
        lambda: events.append("empty_cache"),
    )

    def fake_set_alloc_conf(conf: str) -> None:
        state["conf"] = conf
        state["expandable"] = alloc_conf.conf_flag_enabled(
            conf, alloc_conf.EXPANDABLE_SEGMENTS
        )
        events.append(f"set:{conf}")

    monkeypatch.setattr(alloc_conf, "set_alloc_conf", fake_set_alloc_conf)

    alloc_conf.set_expandable_segments_unless_env_set(True)
    assert events == ["set:max_split_size_mb:64,expandable_segments:True"]

    events.clear()
    alloc_conf.set_expandable_segments_unless_env_set(False)
    assert events == [
        "empty_cache",
        "set:max_split_size_mb:64,expandable_segments:False",
    ]

    events.clear()
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
    alloc_conf.set_expandable_segments_unless_env_set(True)
    assert events == []
