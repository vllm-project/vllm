# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-GPU RDMA rail pinning for the NIXL UCX backend (opt-in).

With UCX_NET_DEVICES listing every rail, each UCX endpoint keeps lanes on
several rails and, under PEER error handling, one failed lane disconnects the
whole endpoint: a single-rail fabric fault then disconnects nearly every P<->D
endpoint (k31 GB300 run A3, 12-11). Pinning each worker's UCX context to the
rail affine to its GPU confines a one-rail fault to that rail's GPUs.

VLLM_K31_NIXL_RAIL_PIN=1 enables it. The candidate rails are the devices in
UCX_NET_DEVICES (or VLLM_K31_NIXL_RAILS, comma list). GPUs and rails are
paired by NUMA node, then in PCI address order within the node; when the
topology cannot be paired one-to-one the env is left unchanged. Must run
before the NIXL agent creates its UCX backend (UCX reads env at that point).
Bandwidth: 2 GB300 nodes, NIXL WRITE VRAM->VRAM, 4 GPUs each: 228-229 GB/s
per node pinned and unpinned (UCX already sends bulk data on the affine rail).
"""

import os

from vllm.logger import init_logger

logger = init_logger(__name__)

_IB_ROOT = "/sys/class/infiniband"
_NV_ROOT = "/sys/bus/pci/drivers/nvidia"


def _numa(pci_dir: str) -> int:
    try:
        with open(os.path.join(pci_dir, "numa_node")) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return -1


def _rail_pci(dev: str) -> str | None:
    try:
        return os.path.basename(os.path.realpath(os.path.join(_IB_ROOT, dev, "device")))
    except OSError:
        return None


def pick_rail(gpu_pci: str, rails: list[str], gpus: list[str] | None = None,
              numa_of=None, rail_pci_of=None) -> str | None:
    """Rail affine to `gpu_pci` (lowercase 'dddd:bb:dd.f'), or None.

    `gpus`, `numa_of` and `rail_pci_of` are injectable for tests.
    """
    numa_of = numa_of or (lambda p: _numa(p))
    rail_pci_of = rail_pci_of or _rail_pci
    if gpus is None:
        try:
            gpus = sorted(x for x in os.listdir(_NV_ROOT) if ":" in x)
        except OSError:
            return None
    gpu_dirs = {g: os.path.join(_NV_ROOT, g) for g in gpus}
    rail_info = []
    for r in rails:
        pci = rail_pci_of(r)
        if pci is None:
            return None
        rail_info.append((r, pci, numa_of(os.path.join(_IB_ROOT, r, "device"))))
    gpu_info = [(g, numa_of(gpu_dirs[g])) for g in gpus]
    if gpu_pci not in gpu_dirs or len(gpu_info) != len(rail_info):
        return None
    my_numa = dict(gpu_info)[gpu_pci]
    g_same = sorted(g for g, n in gpu_info if n == my_numa)
    r_same = sorted((pci, r) for r, pci, n in rail_info if n == my_numa)
    if len(g_same) != len(r_same) or not g_same:
        return None
    return r_same[g_same.index(gpu_pci)][1]


def maybe_pin_rail(device_index: int) -> str | None:
    """Set UCX_NET_DEVICES to this GPU's affine rail when enabled; return it."""
    if os.environ.get("VLLM_K31_NIXL_RAIL_PIN", "0") != "1":
        return None
    src = os.environ.get("VLLM_K31_NIXL_RAILS") or os.environ.get("UCX_NET_DEVICES", "")
    # Keep the full list for any later agent in this process (sleep/wake re-creation).
    os.environ.setdefault("VLLM_K31_NIXL_RAILS", src)
    rails = [d.split(":")[0] for d in src.split(",") if d.strip()]
    if len(rails) < 2:
        logger.warning("K31 NIXL rail pin: fewer than 2 rails in %r; not pinned", src)
        return None
    try:
        import torch

        p = torch.cuda.get_device_properties(device_index)
        gpu_pci = "%04x:%02x:%02x.0" % (p.pci_domain_id, p.pci_bus_id, p.pci_device_id)
    except Exception as e:  # noqa: BLE001
        logger.warning("K31 NIXL rail pin: no GPU PCI address (%s); not pinned", e)
        return None
    rail = pick_rail(gpu_pci, rails)
    if rail is None:
        logger.warning("K31 NIXL rail pin: cannot pair GPU %s with rails %s; not pinned", gpu_pci, rails)
        return None
    port = next((d.split(":")[1] for d in src.split(",") if d.split(":")[0] == rail and ":" in d), "1")
    os.environ["UCX_NET_DEVICES"] = f"{rail}:{port}"
    logger.info("K31 NIXL rail pin: GPU %s (cuda:%d) -> UCX_NET_DEVICES=%s (was %s)",
                gpu_pci, device_index, os.environ["UCX_NET_DEVICES"], src)
    return rail
