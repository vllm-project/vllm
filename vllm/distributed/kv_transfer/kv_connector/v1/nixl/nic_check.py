# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-rank NIXL NIC selection and validation against the node's sysfs.

A ``ucx_net_devices_by_gpu`` table written for one node class can name RDMA
devices that another class does not have (e.g. an InfiniBand-node table on a
RoCE node: ``mlx5_7:1 is not available``). UCX then only warns, the NIXL
handshakes of the affected ranks fail, and decode silently recomputes the KV
locally. This module makes that a start-up error, and offers ``auto``: the
rank's NICs derived from the node itself.

``auto`` uses the rail-optimised netdev names of the data fabric,
``<ib|spx|xdr>_p<plane>r<rail>``: a GPU with node index ``g`` uses rail
``g + 1``, planes ``1..K31_NIXL_AUTO_PLANES`` (default 2), ACTIVE ports only.
On the VR200 node classes this reproduces the hand-written tables exactly
(InfiniBand: GPU0 = mlx5_0 + mlx5_5; RoCE: GPU0 = mlx5_0 + mlx5_1).

Checks (``K31_NIXL_NIC_CHECK``: ``strict`` (default) raises, ``warn`` logs,
``0`` skips): every selected device exists, its port is ACTIVE, and it sits on
the GPU's NUMA node, and (when the node names its fabric netdevs) is a
data-fabric NIC. A rail that differs from ``gpu + 1`` is only logged.
"""

import os
from dataclasses import dataclass, field

import regex as re

from vllm.logger import init_logger

logger = init_logger(__name__)

SYS_IB = "/sys/class/infiniband"
SYS_PCI = "/sys/bus/pci/devices"
_RAIL_RE = re.compile(r"^(?:ib|spx|xdr)_p(\d+)r(\d+)$")


class NixlNicMapError(RuntimeError):
    """The rank's NIC list does not match this node."""


@dataclass
class Nic:
    name: str
    numa: int | None
    ports: dict[str, tuple[str, str]] = field(default_factory=dict)
    plane: int | None = None
    rail: int | None = None


def _read(path: str) -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def _int(v: str) -> int | None:
    try:
        n = int(v)
    except ValueError:
        return None
    return n if n >= 0 else None


def node_nics(sys_ib: str | None = None) -> dict[str, Nic]:
    sys_ib = sys_ib or SYS_IB
    out: dict[str, Nic] = {}
    if not os.path.isdir(sys_ib):
        return out
    for name in sorted(os.listdir(sys_ib)):
        d = os.path.join(sys_ib, name)
        nic = Nic(name, _int(_read(os.path.join(d, "device", "numa_node"))))
        pdir = os.path.join(d, "ports")
        for p in sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []:
            state = _read(os.path.join(pdir, p, "state"))  # e.g. "4: ACTIVE"
            link = _read(os.path.join(pdir, p, "link_layer"))
            nic.ports[p] = (state.split(":")[-1].strip(), link)
        ndir = os.path.join(d, "device", "net")
        for net in sorted(os.listdir(ndir)) if os.path.isdir(ndir) else []:
            m = _RAIL_RE.match(net)
            if m:
                nic.plane, nic.rail = int(m.group(1)), int(m.group(2))
        out[name] = nic
    return out


def gpu_numa(gpu: int, sys_pci: str = SYS_PCI) -> int | None:
    """NUMA node of node-index GPU ``gpu`` (NVML order), or None if unknown."""
    try:
        from vllm.platforms.cuda import CudaPlatform

        bus = CudaPlatform.get_all_gpu_pci_bus_ids()[gpu]
    except Exception as e:  # no NVML (CPU tests) or index out of range
        logger.debug("NIXL NIC check: no PCI bus id for GPU %d: %r", gpu, e)
        return None
    return gpu_numa_from_bus(bus, sys_pci)


def gpu_numa_from_bus(bus: str, sys_pci: str = SYS_PCI) -> int | None:
    dom, _, rest = bus.lower().partition(":")
    bdf = "%04x:%s" % (int(dom, 16), rest)
    return _int(_read(os.path.join(sys_pci, bdf, "numa_node")))


def auto_devices(
    gpu: int, nics: dict[str, Nic], planes: int | None = None
) -> list[str]:
    if planes is None:
        planes = int(os.environ.get("K31_NIXL_AUTO_PLANES", "2"))
    rail = gpu + 1
    picked = []
    for nic in sorted(nics.values(), key=lambda n: (n.plane or 0, n.name)):
        if nic.rail != rail or nic.plane is None or nic.plane > planes:
            continue
        for p, (state, _) in sorted(nic.ports.items()):
            if state == "ACTIVE":
                picked.append(f"{nic.name}:{p}")
                break
    return picked


def check_devices(
    devices: list[str], gpu: int, nics: dict[str, Nic], numa: int | None
) -> tuple[list[str], list[str]]:
    """(errors, warnings) for this rank's device list."""
    errors, warnings = [], []
    fabric = any(n.rail is not None for n in nics.values())
    if not devices:
        errors.append(f"GPU {gpu}: empty NIC list")
    for dev in devices:
        name, _, port = dev.partition(":")
        port = port or "1"
        nic = nics.get(name)
        if nic is None:
            errors.append(f"GPU {gpu}: {dev} does not exist on this node "
                          f"(RDMA devices: {','.join(sorted(nics)) or 'none'})")
            continue
        if fabric and nic.rail is None:
            errors.append(f"GPU {gpu}: {dev} is not a data-fabric NIC (no rail netdev)")
        state = nic.ports.get(port, ("absent", ""))[0]
        if state != "ACTIVE":
            errors.append(f"GPU {gpu}: {dev} port state {state}")
        if numa is not None and nic.numa is not None and nic.numa != numa:
            errors.append(f"GPU {gpu}: {dev} is on NUMA {nic.numa}, GPU on NUMA {numa}")
        if nic.rail is not None and nic.rail != gpu + 1:
            warnings.append(f"GPU {gpu}: {dev} is rail {nic.rail}, expected {gpu + 1}")
    return errors, warnings


def select_and_check(
    devices: str | None,
    gpu: int,
    sys_ib: str | None = None,
    numa: int | None = -1,
) -> str | None:
    """Resolve ``auto`` and validate the rank's list (comma-separated devices).

    Returns the device string to export as UCX_NET_DEVICES (None = leave the
    inherited value). ``numa=-1`` looks the GPU's NUMA node up via NVML."""
    mode = os.environ.get("K31_NIXL_NIC_CHECK", "strict").strip().lower()
    if devices is None:
        return None
    if mode in ("0", "off", "false") and devices != "auto":
        return devices
    nics = node_nics(sys_ib)
    if devices == "auto":
        picked = auto_devices(gpu, nics)
        if not picked:
            raise NixlNicMapError(
                f"NIXL ucx_net_devices_by_gpu=auto: no ACTIVE data-fabric NIC of "
                f"rail {gpu + 1} on this node (RDMA devices: "
                f"{','.join(sorted(nics)) or 'none'})"
            )
        devices = ",".join(picked)
        logger.info("NIXL: auto NICs for local GPU %d: %s", gpu, devices)
    if mode in ("0", "off", "false"):
        return devices
    if not nics:
        logger.warning("NIXL NIC check skipped: %s is empty or absent", sys_ib or SYS_IB)
        return devices
    if numa == -1:
        numa = gpu_numa(gpu)
    errors, warnings = check_devices(devices.split(","), gpu, nics, numa)
    for w in warnings:
        logger.warning("NIXL NIC map: %s", w)
    if errors:
        msg = "NIXL NIC map does not match this node: " + "; ".join(errors)
        if mode == "warn":
            logger.error("%s (K31_NIXL_NIC_CHECK=warn: continuing)", msg)
        else:
            raise NixlNicMapError(
                msg + " (fix the render's ucx_net_devices_by_gpu or use 'auto'; "
                "K31_NIXL_NIC_CHECK=warn to continue anyway)"
            )
    return devices
