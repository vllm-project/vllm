# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL UCX transport options: per-GPU NICs, the NIC check against a fake sysfs,
and the opt-in UCX environment defaults. CPU only."""

import os
from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import nic_check
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
    NixlConnectorWorker,
)

pytestmark = pytest.mark.cpu_test

_UCX_ENV = (
    "UCX_NET_DEVICES",
    "UCX_GPU_NIC_ASSIGNMENT_MODE",
    "UCX_RNDV_PIPELINE_ERROR_HANDLING",
)

# Two synthetic node classes with rail-optimised netdev names:
# device -> (NUMA node, netdev). GPUs 0-1 sit on NUMA 0, GPUs 2-3 on NUMA 1.
# Class A: two planes per rail.
CLASS_A = {
    "mlx5_0": (0, "ib_p1r1"),
    "mlx5_5": (0, "ib_p2r1"),
    "mlx5_1": (0, "ib_p1r2"),
    "mlx5_2": (0, "ib_p2r2"),
    "mlx5_7": (1, "ib_p1r3"),
    "mlx5_8": (1, "ib_p2r3"),
    "mlx5_6": (1, "ib_p1r4"),
    "mlx5_11": (1, "ib_p2r4"),
}
# Class B: four planes per rail, plus Ethernet NICs that are not on the fabric.
CLASS_B = {
    f"mlx5_{d}": (n, f"spx_p{p}r{r}")
    for d, n, p, r in [
        (0, 0, 1, 1),
        (1, 0, 2, 1),
        (8, 0, 3, 1),
        (9, 0, 4, 1),
        (2, 0, 1, 2),
        (3, 0, 2, 2),
        (4, 0, 3, 2),
        (5, 0, 4, 2),
        (10, 1, 1, 3),
        (11, 1, 2, 3),
        (18, 1, 3, 3),
        (19, 1, 4, 3),
        (12, 1, 1, 4),
        (13, 1, 2, 4),
        (14, 1, 3, 4),
        (15, 1, 4, 4),
    ]
}
CLASS_B_ETH = {"mlx5_6": 0, "mlx5_7": 0, "mlx5_16": 1, "mlx5_17": 1}
MAP_A = (
    "0=mlx5_0:1+mlx5_5:1;1=mlx5_1:1+mlx5_2:1;"
    "2=mlx5_7:1+mlx5_8:1;3=mlx5_6:1+mlx5_11:1"
)
MAP_B = (
    "0=mlx5_0:1+mlx5_1:1;1=mlx5_2:1+mlx5_3:1;"
    "2=mlx5_10:1+mlx5_11:1;3=mlx5_12:1+mlx5_13:1"
)
GPU_NUMA = {0: 0, 1: 0, 2: 1, 3: 1}


@pytest.fixture(autouse=True)
def _restore_ucx_env(monkeypatch):
    # monkeypatch restores whatever the selection code sets.
    for name in _UCX_ENV:
        monkeypatch.delenv(name, raising=False)
    yield


@pytest.fixture
def no_sysfs(monkeypatch, tmp_path):
    """Run the NIC check against an empty sysfs (it is then skipped)."""
    monkeypatch.setattr(nic_check, "SYS_IB", str(tmp_path / "absent"))


def _mk(root, table, eth=None, down=()):
    for dev, (numa, net) in table.items():
        d = root / dev
        (d / "ports" / "1").mkdir(parents=True)
        state = "1: DOWN\n" if dev in down else "4: ACTIVE\n"
        (d / "ports" / "1" / "state").write_text(state)
        (d / "ports" / "1" / "link_layer").write_text("InfiniBand\n")
        (d / "device" / "net" / net).mkdir(parents=True)
        (d / "device" / "numa_node").write_text(f"{numa}\n")
    for dev, numa in (eth or {}).items():  # Ethernet: no rail netdev
        d = root / dev
        (d / "ports" / "1").mkdir(parents=True)
        (d / "ports" / "1" / "state").write_text("4: ACTIVE\n")
        (d / "ports" / "1" / "link_layer").write_text("Ethernet\n")
        (d / "device" / "net" / f"enp{dev}").mkdir(parents=True)
        (d / "device" / "numa_node").write_text(f"{numa}\n")
    return str(root)


def _select(monkeypatch, sysroot, spec, gpu, mode="strict"):
    monkeypatch.setattr(nic_check, "SYS_IB", sysroot)
    monkeypatch.setattr(nic_check, "gpu_numa", lambda g: GPU_NUMA[g])
    monkeypatch.setenv("UCX_NET_DEVICES", "inherited")
    NixlConnectorWorker._select_ucx_net_devices(spec, gpu=gpu, nic_check_mode=mode)
    return os.environ["UCX_NET_DEVICES"]


# ---------------------------------------------------------------------------
# Table parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gpu,expected",
    [
        (0, "mlx5_0:1,mlx5_1:1"),
        (1, "mlx5_0:1,mlx5_1:1"),
        (2, "mlx5_6:1"),
        (3, "mlx5_6:1"),
        (4, "inherited"),
    ],
)
def test_select_ucx_net_devices(monkeypatch, no_sysfs, gpu, expected):
    monkeypatch.setenv("UCX_NET_DEVICES", "inherited")
    pinned = NixlConnectorWorker._select_ucx_net_devices(
        "0-1=mlx5_0:1,mlx5_1:1; 2-3=mlx5_6:1", gpu=gpu
    )
    assert pinned is (expected != "inherited")
    assert os.environ["UCX_NET_DEVICES"] == expected
    # No table: the environment is untouched.
    assert NixlConnectorWorker._select_ucx_net_devices(None, gpu=gpu) is False
    assert os.environ["UCX_NET_DEVICES"] == expected


def test_select_ucx_net_devices_plus_separator(monkeypatch, no_sysfs):
    monkeypatch.setenv("UCX_NET_DEVICES", "inherited")
    NixlConnectorWorker._select_ucx_net_devices("0-1=a:1+b:1;2-3=c:1+d:1", gpu=3)
    assert os.environ["UCX_NET_DEVICES"] == "c:1,d:1"


@pytest.mark.parametrize(
    "visible,expected", [("2", "c:1,d:1"), ("1", "a:1,b:1"), ("", "a:1,b:1")]
)
def test_ucx_net_devices_use_the_physical_gpu(
    monkeypatch, no_sysfs, visible, expected
):
    """A DP rank launched with its own CUDA_VISIBLE_DEVICES sees ordinal 0; the
    NIC table is keyed by the node's physical GPU index."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker
    from vllm.platforms.cuda import CudaPlatform

    monkeypatch.setattr(base_worker, "current_platform", CudaPlatform)
    monkeypatch.setenv("UCX_NET_DEVICES", "inherited")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    NixlConnectorWorker._select_ucx_net_devices("0-1=a:1+b:1;2-3=c:1+d:1")
    assert os.environ["UCX_NET_DEVICES"] == expected


# ---------------------------------------------------------------------------
# UCX environment opt-ins
# ---------------------------------------------------------------------------


def _config(**extra):
    return SimpleNamespace(
        get_from_extra_config=lambda key, default: extra.get(key, default)
    )


def test_no_options_leave_the_environment_untouched(monkeypatch):
    """Stock behaviour: without the opt-in keys no UCX variable is set, even
    when UCX_NET_DEVICES is inherited."""
    monkeypatch.setenv("UCX_NET_DEVICES", "mlx5_0:1")
    NixlConnectorWorker._configure_ucx_transport_env(_config())
    assert os.environ["UCX_NET_DEVICES"] == "mlx5_0:1"
    assert "UCX_GPU_NIC_ASSIGNMENT_MODE" not in os.environ
    assert "UCX_RNDV_PIPELINE_ERROR_HANDLING" not in os.environ


def test_pinned_nics_turn_off_gpu_nic_assignment(monkeypatch, no_sysfs):
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    NixlConnectorWorker._configure_ucx_transport_env(
        _config(ucx_net_devices_by_gpu="0-1023=mlx5_0:1")
    )
    assert os.environ["UCX_NET_DEVICES"] == "mlx5_0:1"
    assert os.environ["UCX_GPU_NIC_ASSIGNMENT_MODE"] == "off"
    assert "UCX_RNDV_PIPELINE_ERROR_HANDLING" not in os.environ


@pytest.mark.parametrize(
    "disable,pinned,net_devices,expected",
    [
        (None, False, "mlx5_0:1", None),  # inherited list only: untouched
        (None, True, "mlx5_0:1", "off"),
        (True, False, "mlx5_0:1", "off"),
        (False, True, "mlx5_0:1", None),
        (True, False, None, None),  # no list: nothing to protect
    ],
)
def test_gpu_nic_assignment_opt_in(
    monkeypatch, disable, pinned, net_devices, expected
):
    if net_devices is not None:
        monkeypatch.setenv("UCX_NET_DEVICES", net_devices)
    NixlConnectorWorker._set_ucx_env_opt_ins(
        disable_gpu_nic_assignment=disable, nics_pinned=pinned
    )
    assert os.environ.get("UCX_GPU_NIC_ASSIGNMENT_MODE") == expected


def test_explicit_gpu_nic_assignment_wins(monkeypatch):
    monkeypatch.setenv("UCX_NET_DEVICES", "mlx5_0:1")
    monkeypatch.setenv("UCX_GPU_NIC_ASSIGNMENT_MODE", "auto")
    NixlConnectorWorker._set_ucx_env_opt_ins(disable_gpu_nic_assignment=True)
    assert os.environ["UCX_GPU_NIC_ASSIGNMENT_MODE"] == "auto"


@pytest.mark.parametrize(
    "value,explicit,expected",
    [
        (None, None, None),
        (False, None, "n"),
        (True, None, "y"),
        ("n", None, "n"),
        (False, "y", "y"),
    ],
)
def test_rndv_pipeline_error_handling_opt_in(
    monkeypatch, value, explicit, expected
):
    if explicit is not None:
        monkeypatch.setenv("UCX_RNDV_PIPELINE_ERROR_HANDLING", explicit)
    NixlConnectorWorker._set_ucx_env_opt_ins(rndv_pipeline_error_handling=value)
    assert os.environ.get("UCX_RNDV_PIPELINE_ERROR_HANDLING") == expected


# ---------------------------------------------------------------------------
# NIC check against a fake sysfs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gpu", [0, 1, 2, 3])
@pytest.mark.parametrize("cls", ["a", "b"])
def test_class_tables_pass_the_check(tmp_path, monkeypatch, cls, gpu):
    if cls == "a":
        table, eth, ref = CLASS_A, None, MAP_A
    else:
        table, eth, ref = CLASS_B, CLASS_B_ETH, MAP_B
    root = _mk(tmp_path, table, eth)
    want = dict(e.split("=") for e in ref.split(";"))[str(gpu)].replace("+", ",")
    # The class's own table passes the check unchanged.
    assert _select(monkeypatch, root, ref, gpu) == want


@pytest.mark.parametrize("gpu", [2, 3])
def test_other_class_table_raises_when_strict(tmp_path, monkeypatch, gpu):
    root = _mk(tmp_path, CLASS_B, CLASS_B_ETH)
    with pytest.raises(nic_check.NixlNicMapError, match="mlx5_[67]"):
        _select(monkeypatch, root, MAP_A, gpu)


def test_numa_local_wrong_rail_only_warns(tmp_path, monkeypatch):
    # GPU0's class-A entry exists on class B (rails 1 and 2, NUMA 0): not an
    # error, only the rail warning.
    root = _mk(tmp_path, CLASS_B, CLASS_B_ETH)
    assert _select(monkeypatch, root, MAP_A, 0) == "mlx5_0:1,mlx5_5:1"


def test_cross_numa_and_down_port_raise(tmp_path, monkeypatch):
    root = _mk(tmp_path, CLASS_A, down=("mlx5_8",))
    with pytest.raises(nic_check.NixlNicMapError, match="NUMA 1, GPU on NUMA 0"):
        _select(monkeypatch, root, "0=mlx5_7:1", 0)
    with pytest.raises(nic_check.NixlNicMapError, match="port state DOWN"):
        _select(monkeypatch, root, MAP_A, 2)


def test_warn_is_the_default_and_off_skips(tmp_path, monkeypatch):
    root = _mk(tmp_path, CLASS_B, CLASS_B_ETH)
    monkeypatch.setattr(nic_check, "SYS_IB", root)
    monkeypatch.setattr(nic_check, "gpu_numa", lambda g: GPU_NUMA[g])
    # Default mode (warn): logs, continues with the given list.
    NixlConnectorWorker._select_ucx_net_devices(MAP_A, gpu=2)
    assert os.environ["UCX_NET_DEVICES"] == "mlx5_7:1,mlx5_8:1"
    assert _select(monkeypatch, root, MAP_A, 3, mode="off") == "mlx5_6:1,mlx5_11:1"
    assert _select(monkeypatch, root, MAP_A, 3, mode=False) == "mlx5_6:1,mlx5_11:1"


def test_invalid_mode_raises():
    with pytest.raises(ValueError, match="nic_check"):
        nic_check.normalize_mode("sometimes")


def test_no_sysfs_skips_check(tmp_path, monkeypatch):
    sysroot = str(tmp_path / "absent")
    assert _select(monkeypatch, sysroot, MAP_A, 2) == "mlx5_7:1,mlx5_8:1"


def test_gpu_numa_from_bus(tmp_path):
    d = tmp_path / "000a:81:00.0"
    d.mkdir()
    (d / "numa_node").write_text("1\n")
    assert nic_check.gpu_numa_from_bus("0000000A:81:00.0", str(tmp_path)) == 1
