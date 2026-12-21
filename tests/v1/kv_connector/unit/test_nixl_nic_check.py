# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL NIC map: node-class check and ``auto`` selection (fake sysfs)."""

import os

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import nic_check

# VR200 node classes (sysfs): dev -> (numa, netdev)
XDR = {"mlx5_0": (0, "ib_p1r1"), "mlx5_5": (0, "ib_p2r1"), "mlx5_1": (0, "ib_p1r2"),
       "mlx5_2": (0, "ib_p2r2"), "mlx5_7": (1, "ib_p1r3"), "mlx5_8": (1, "ib_p2r3"),
       "mlx5_6": (1, "ib_p1r4"), "mlx5_11": (1, "ib_p2r4")}
SPX = {f"mlx5_{d}": (n, f"spx_p{p}r{r}") for d, n, p, r in [
    (0, 0, 1, 1), (1, 0, 2, 1), (8, 0, 3, 1), (9, 0, 4, 1), (2, 0, 1, 2), (3, 0, 2, 2),
    (4, 0, 3, 2), (5, 0, 4, 2), (10, 1, 1, 3), (11, 1, 2, 3), (18, 1, 3, 3), (19, 1, 4, 3),
    (12, 1, 1, 4), (13, 1, 2, 4), (14, 1, 3, 4), (15, 1, 4, 4)]}
SPX_ETH = {"mlx5_6": 0, "mlx5_7": 0, "mlx5_16": 1, "mlx5_17": 1}
XDR_MAP = "0=mlx5_0:1+mlx5_5:1;1=mlx5_1:1+mlx5_2:1;2=mlx5_7:1+mlx5_8:1;3=mlx5_6:1+mlx5_11:1"
SPX_MAP = "0=mlx5_0:1+mlx5_1:1;1=mlx5_2:1+mlx5_3:1;2=mlx5_10:1+mlx5_11:1;3=mlx5_12:1+mlx5_13:1"
GPU_NUMA = {0: 0, 1: 0, 2: 1, 3: 1}


def _mk(root, table, eth=None, down=()):
    for dev, (numa, net) in table.items():
        d = root / dev
        (d / "ports" / "1").mkdir(parents=True)
        (d / "ports" / "1" / "state").write_text("1: DOWN\n" if dev in down else "4: ACTIVE\n")
        (d / "ports" / "1" / "link_layer").write_text("InfiniBand\n")
        (d / "device" / "net" / net).mkdir(parents=True)
        (d / "device" / "numa_node").write_text(f"{numa}\n")
    for dev, numa in (eth or {}).items():  # os/storage Ethernet: no rail netdev
        d = root / dev
        (d / "ports" / "1").mkdir(parents=True)
        (d / "ports" / "1" / "state").write_text("4: ACTIVE\n")
        (d / "ports" / "1" / "link_layer").write_text("Ethernet\n")
        (d / "device" / "net" / f"enp{dev}").mkdir(parents=True)
        (d / "device" / "numa_node").write_text(f"{numa}\n")
    return str(root)


def _select(monkeypatch, sysroot, spec, gpu):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    monkeypatch.setattr(nic_check, "SYS_IB", sysroot)
    monkeypatch.setattr(nic_check, "gpu_numa", lambda g: GPU_NUMA[g])
    monkeypatch.setenv("UCX_NET_DEVICES", "inherited")
    NixlConnectorWorker._select_ucx_net_devices(spec, gpu=gpu)
    return os.environ["UCX_NET_DEVICES"]


@pytest.mark.parametrize("gpu", [0, 1, 2, 3])
@pytest.mark.parametrize("cls", ["xdr", "spx"])
def test_auto_reproduces_class_tables(tmp_path, monkeypatch, cls, gpu):
    table, eth, ref = (XDR, None, XDR_MAP) if cls == "xdr" else (SPX, SPX_ETH, SPX_MAP)
    root = _mk(tmp_path, table, eth)
    want = dict(e.split("=") for e in ref.split(";"))[str(gpu)].replace("+", ",")
    assert _select(monkeypatch, root, "auto", gpu) == want
    # the class's own table passes the check unchanged
    assert _select(monkeypatch, root, ref, gpu) == want


@pytest.mark.parametrize("gpu", [2, 3])
def test_xdr_table_on_spx_node_raises(tmp_path, monkeypatch, gpu):
    """An xdr table on an spx node ('mlx5_7:1 is not available')."""
    root = _mk(tmp_path, SPX, SPX_ETH)
    with pytest.raises(nic_check.NixlNicMapError, match="mlx5_[67]"):
        _select(monkeypatch, root, XDR_MAP, gpu)


def test_xdr_table_on_spx_node_gpu0_numa_ok_but_wrong_rail_warns(tmp_path, monkeypatch):
    # GPU0's xdr entry mlx5_0+mlx5_5 exists on spx (rail 1 and rail 2, NUMA 0): not an
    # error (NUMA-local), only the rail warning.
    root = _mk(tmp_path, SPX, SPX_ETH)
    assert _select(monkeypatch, root, XDR_MAP, 0) == "mlx5_0:1,mlx5_5:1"


def test_cross_numa_and_down_port_raise(tmp_path, monkeypatch):
    root = _mk(tmp_path, XDR, down=("mlx5_8",))
    with pytest.raises(nic_check.NixlNicMapError, match="NUMA 1, GPU on NUMA 0"):
        _select(monkeypatch, root, "0=mlx5_7:1", 0)
    with pytest.raises(nic_check.NixlNicMapError, match="port state DOWN"):
        _select(monkeypatch, root, XDR_MAP, 2)
    # auto skips the DOWN port
    assert _select(monkeypatch, root, "auto", 2) == "mlx5_7:1"


def test_warn_and_off_modes(tmp_path, monkeypatch):
    root = _mk(tmp_path, SPX, SPX_ETH)
    monkeypatch.setenv("K31_NIXL_NIC_CHECK", "warn")
    assert _select(monkeypatch, root, XDR_MAP, 2) == "mlx5_7:1,mlx5_8:1"
    monkeypatch.setenv("K31_NIXL_NIC_CHECK", "0")
    assert _select(monkeypatch, root, XDR_MAP, 3) == "mlx5_6:1,mlx5_11:1"


def test_auto_without_fabric_raises(tmp_path, monkeypatch):
    root = _mk(tmp_path, {}, SPX_ETH)
    with pytest.raises(nic_check.NixlNicMapError, match="no ACTIVE data-fabric NIC"):
        _select(monkeypatch, root, "auto", 0)


def test_no_sysfs_skips_check(tmp_path, monkeypatch):
    assert _select(monkeypatch, str(tmp_path / "absent"), XDR_MAP, 2) == "mlx5_7:1,mlx5_8:1"


def test_gpu_numa_from_bus(tmp_path):
    d = tmp_path / "000a:81:00.0"
    d.mkdir()
    (d / "numa_node").write_text("1\n")
    assert nic_check.gpu_numa_from_bus("0000000A:81:00.0", str(tmp_path)) == 1
