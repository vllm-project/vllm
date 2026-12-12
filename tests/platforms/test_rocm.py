# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""amdsmi lists every GPU of the host and ignores the device visibility env
vars, so its answers have to be taken for the GPU this process uses."""

import multiprocessing
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm-specific tests"
)


@dataclass(frozen=True)
class Gpu:
    bdf: str
    gcn_arch: str
    device_id: str
    market_name: str
    vram: int
    numa_node: int = 0

    @property
    def uuid(self) -> str:
        return f"uuid-of-{self.bdf}"


RX_9070 = Gpu("0000:65:00.0", "gfx1201", "0x7550", "AMD Radeon RX 9070", 16 << 30)
RADEON_8060S = Gpu(
    "0000:c6:00.0", "gfx1151", "0x1586", "AMD Radeon 8060S Graphics", 1 << 30
)
# Two sockets with four GPUs each.
MI300X_HOST = [
    Gpu(
        f"0000:{bus:02x}:00.0",
        "gfx942",
        "0x74a1",
        "AMD Instinct MI300X",
        192 << 30,
        numa_node=bus // 0x50,
    )
    for bus in range(0x10, 0x90, 0x10)
]


@pytest.fixture
def rocm():
    import vllm.platforms.rocm as rocm

    return rocm


@pytest.fixture
def host(rocm, monkeypatch):
    """Fake host: `amdsmi` is what amdsmi lists, `visible` is what torch.cuda
    enumerates for this process, each in its own order. `xgmi` holds the
    groups of GPUs that are linked by XGMI."""
    host = SimpleNamespace(amdsmi=[], visible=[], xgmi=[], cuda_queries=[])

    def cuda_get_device_properties(device, names, init_cuda=False):
        host.cuda_queries.append(SimpleNamespace(device=device, init_cuda=init_cuda))
        index = 0 if device == "cuda" else device
        if index >= len(host.visible):
            raise RuntimeError("No HIP GPUs are available")
        gpu = host.visible[index]
        domain, bus, dev = (int(x, 16) for x in gpu.bdf.split(".")[0].split(":"))
        props = {
            "gcnArchName": gpu.gcn_arch,
            "pci_domain_id": domain,
            "pci_bus_id": bus,
            "pci_device_id": dev,
        }
        return tuple(props[name] for name in names)

    def link_type(gpu, peer):
        linked = any(gpu in group and peer in group for group in host.xgmi)
        return {"hops": 1, "type": 2} if linked else {"hops": 2, "type": 1}

    monkeypatch.setattr(rocm, "amdsmi_init", lambda: None)
    monkeypatch.setattr(rocm, "amdsmi_shut_down", lambda: None)
    monkeypatch.setattr(rocm, "amdsmi_get_processor_handles", lambda: host.amdsmi)
    monkeypatch.setattr(
        rocm,
        "amdsmi_get_gpu_asic_info",
        lambda gpu: {
            "target_graphics_version": gpu.gcn_arch,
            "device_id": gpu.device_id,
            "market_name": gpu.market_name,
        },
    )
    monkeypatch.setattr(rocm, "amdsmi_get_gpu_memory_total", lambda gpu, _: gpu.vram)
    monkeypatch.setattr(rocm, "amdsmi_get_gpu_device_bdf", lambda gpu: gpu.bdf)
    monkeypatch.setattr(rocm, "amdsmi_get_gpu_device_uuid", lambda gpu: gpu.uuid)
    monkeypatch.setattr(
        rocm, "amdsmi_topo_get_numa_node_number", lambda gpu: gpu.numa_node
    )
    monkeypatch.setattr(rocm, "amdsmi_topo_get_link_type", link_type)
    monkeypatch.setattr(rocm, "cuda_get_device_properties", cuda_get_device_properties)
    monkeypatch.setattr(
        rocm, "_rocm_device_count_stateless", lambda _: len(host.visible)
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    rocm.RocmPlatform.get_device_name.cache_clear()
    yield host
    rocm.RocmPlatform.get_device_name.cache_clear()


def test_uniform_host_does_not_query_cuda(rocm, host):
    host.amdsmi = host.visible = MI300X_HOST[:4]
    assert rocm._get_gcn_arch() == "gfx942"
    assert rocm.RocmPlatform.get_device_name(3) == "AMD_Instinct_MI300X"
    assert rocm.RocmPlatform.get_device_total_memory(3) == 192 << 30
    assert rocm.RocmPlatform.get_all_device_numa_nodes() == [0, 0, 0, 0]
    assert host.cuda_queries == []


def test_mixed_host_uses_visible_device(rocm, host):
    host.amdsmi = [RX_9070, RADEON_8060S]
    host.visible = [RADEON_8060S, RX_9070]
    assert rocm._get_gcn_arch() == "gfx1151"
    assert rocm.RocmPlatform.get_device_name(0) == "AMD_Radeon_8060S"
    assert rocm.RocmPlatform.get_device_total_memory(0) == 1 << 30
    assert rocm.RocmPlatform.get_device_uuid(0) == RADEON_8060S.uuid
    assert rocm.RocmPlatform.get_device_name(1) == "AMD_Radeon_RX9070XT"
    assert rocm.RocmPlatform.get_device_total_memory(1) == 16 << 30
    assert rocm.RocmPlatform.get_device_uuid(1) == RX_9070.uuid
    # The queries run in a subprocess, CUDA stays uninitialized here.
    assert not any(query.init_cuda for query in host.cuda_queries)


def test_mixed_host_uses_device_selected_by_env(rocm, host, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    host.amdsmi = [RX_9070, RADEON_8060S]
    host.visible = [RX_9070]
    assert rocm._get_gcn_arch() == "gfx1201"
    assert rocm.RocmPlatform.get_device_name(0) == "AMD_Radeon_RX9070XT"
    assert rocm.RocmPlatform.get_device_total_memory(0) == 16 << 30
    assert rocm.RocmPlatform.get_device_uuid(0) == RX_9070.uuid


def test_mixed_host_without_visible_device(rocm, host):
    host.amdsmi = [RX_9070, RADEON_8060S]
    assert rocm._get_gcn_arch() == "gfx1201"


def test_daemonic_process_queries_cuda_directly(rocm, host, monkeypatch):
    """A daemonic process cannot start the subprocess of the query."""
    monkeypatch.setitem(multiprocessing.current_process()._config, "daemon", True)
    host.amdsmi = [RX_9070, RADEON_8060S]
    host.visible = [RADEON_8060S, RX_9070]
    assert rocm._get_gcn_arch() == "gfx1151"
    assert rocm.RocmPlatform.get_device_name(0) == "AMD_Radeon_8060S"
    assert all(query.init_cuda for query in host.cuda_queries)


def test_numa_nodes_follow_visible_devices(rocm, host):
    host.amdsmi = MI300X_HOST
    host.visible = MI300X_HOST[4:] + MI300X_HOST[:4]
    assert rocm.RocmPlatform.get_all_device_numa_nodes() == [1, 1, 1, 1, 0, 0, 0, 0]


def test_xgmi_links_follow_visible_devices(rocm, host):
    host.amdsmi = MI300X_HOST
    # The GPUs of the two sockets alternate in the order this process sees.
    host.visible = [
        gpu for pair in zip(MI300X_HOST[:4], MI300X_HOST[4:]) for gpu in pair
    ]
    host.xgmi = [MI300X_HOST[:4], MI300X_HOST[4:]]
    assert rocm.RocmPlatform.is_fully_connected([0, 2, 4, 6])
    assert rocm.RocmPlatform.is_fully_connected([1, 3, 5, 7])
    assert not rocm.RocmPlatform.is_fully_connected([0, 1])


def test_xgmi_links_of_devices_this_process_does_not_see(rocm, host, monkeypatch):
    """Physical device IDs are taken as amdsmi indices, as before."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    host.amdsmi = MI300X_HOST
    host.visible = [MI300X_HOST[0]]
    host.xgmi = [MI300X_HOST[:4], MI300X_HOST[4:]]
    assert rocm.RocmPlatform.is_fully_connected([4, 5])
    assert not rocm.RocmPlatform.is_fully_connected([3, 4])
