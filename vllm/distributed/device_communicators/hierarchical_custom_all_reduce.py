# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hierarchical two-lap custom all-reduce for small messages on two-socket PCIe-only gfx950.

On a two-socket MI350P host (gfx950, GPUs 0-3 on socket 0 and 4-7 on socket 1,
PCIe-only with no xGMI), a flat 8-rank one-shot custom all-reduce sends 4/7 of
each rank's peer reads across the inter-socket link. Splitting the 8-rank
reduction into two exact AITER FlyDSL one-shot laps:

    1. Intra-socket 4-rank one-shot (GPUs 0-3 and 4-7)
    2. Cross-socket 2-rank one-shot (pairs (0,4), (1,5), (2,6), (3,7))

cuts cross-socket traffic to 1x message size per GPU and outperforms the flat
8-rank one-shot across [64 KiB, 560 KiB) (e.g., 19.7 us vs 25.1 us at 112 KiB,
32.2 us vs 42.3 us at 224 KiB, 58.6 us vs 77.6 us at 448 KiB on MI350P).
Below 64 KiB the extra kernel launch dominates (flat one-shot wins); at 560 KiB
and above, hierarchical RCCL (reduce-scatter + cross-socket AR + all-gather)
takes over.

Both laps use BF16/FP16/FP32 inputs with FP32 accumulation (exact arithmetic,
differing from flat reduction only in summation order / one intermediate
rounding), write to static IPC inboxes, and are CUDA-graph safe without
capture-time buffer registration.
"""

from __future__ import annotations

import socket
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _gpu_socket_id(device_index: int) -> int | None:
    """Return the physical CPU package (socket) id for a ROCm GPU via sysfs."""
    try:
        props = torch.cuda.get_device_properties(device_index)
        bdf = (
            f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:"
            f"{props.pci_device_id:02x}.0"
        )
        numa_path = Path(f"/sys/bus/pci/devices/{bdf}/numa_node")
        numa_node = int(numa_path.read_text().strip())
        if numa_node < 0:
            return None
        cpulist_path = Path(f"/sys/devices/system/node/node{numa_node}/cpulist")
        first_cpu = cpulist_path.read_text().strip().split(",")[0].split("-")[0]
        pkg_path = Path(
            f"/sys/devices/system/cpu/cpu{first_cpu}/topology/physical_package_id"
        )
        return int(pkg_path.read_text().strip())
    except (AttributeError, OSError, ValueError):
        logger.debug(
            "HierarchicalCustomAllReduce: failed to resolve socket id for device %d",
            device_index,
            exc_info=True,
        )
        return None


def _pcie_links_only(physical_device_ids: list[int]) -> bool:
    """Return True iff every pair of physical GPUs is linked over PCIe (no xGMI)."""
    try:
        from vllm.platforms import rocm
    except ImportError:
        return False

    try:
        rocm.amdsmi_init()
        try:
            handles = rocm.amdsmi_get_processor_handles()
            for i, a in enumerate(physical_device_ids):
                for b in physical_device_ids[i + 1 :]:
                    # amdsmi link type 1 is PCIe (type 2 is xGMI)
                    link = rocm.amdsmi_topo_get_link_type(handles[a], handles[b])
                    if link["type"] != 1:
                        return False
        finally:
            rocm.amdsmi_shut_down()
        return True
    except (rocm.AmdSmiException, AttributeError, IndexError, KeyError, OSError):
        logger.debug(
            "HierarchicalCustomAllReduce: PCIe link topology check failed",
            exc_info=True,
        )
        return False


def _is_two_socket_pcie_gfx950(group: ProcessGroup, device: torch.device) -> bool:
    """Return True if this 8-rank TP group spans two sockets on PCIe-only gfx950."""
    if not current_platform.is_rocm():
        return False
    if dist.get_world_size(group) != 8:
        return False
    try:
        from vllm.platforms.rocm import on_gfx950

        if not on_gfx950():
            return False
    except (ImportError, RuntimeError):
        return False

    # Require a single host, PCIe-only links (no xGMI), and two balanced
    # 4-GPU sockets (0-3 and 4-7).
    dev_idx = device.index if device.index is not None else 0
    physical_id = current_platform.device_id_to_physical_device_id(dev_idx)
    info = (socket.gethostname(), physical_id, _gpu_socket_id(dev_idx))
    infos: list[tuple[str, int, int | None] | None] = [None] * 8
    dist.all_gather_object(infos, info, group=group)
    if any(x is None for x in infos):
        return False
    hosts, physical_ids, socks = zip(*infos)  # type: ignore[arg-type]
    if len(set(hosts)) != 1 or not _pcie_links_only(list(physical_ids)):
        return False
    if any(s is None for s in socks):
        return False
    return (
        len(set(socks[:4])) == 1
        and len(set(socks[4:])) == 1
        and socks[0] != socks[4]
    )


class HierarchicalCustomAllReduce:
    """Two-lap (4-rank intra-socket + 2-rank cross-socket) AITER one-shot AR."""

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        min_bytes: int = 65536,
        max_bytes: int = 573440,
    ) -> None:
        self.disabled = True
        self._min_bytes = min_bytes
        self._max_bytes = max_bytes
        self._socket_ca = None
        self._pair_ca = None

        if max_bytes <= min_bytes or min_bytes < 0:
            return

        dev = torch.device(device) if not isinstance(device, torch.device) else device
        if not _is_two_socket_pcie_gfx950(group, dev):
            return

        rank = dist.get_rank(group)
        global_ranks = dist.get_process_group_ranks(group)
        sockets = [
            dist.new_group(global_ranks[0:4], backend="gloo"),
            dist.new_group(global_ranks[4:8], backend="gloo"),
        ]
        cross = [
            dist.new_group([global_ranks[i], global_ranks[i + 4]], backend="gloo")
            for i in range(4)
        ]

        ok = True
        socket_ca = None
        pair_ca = None
        try:
            from aiter.dist.device_communicators.custom_all_reduce import (
                CustomAllreduce as AiterCA,
            )

            buf_size = max(2 * max_bytes, 1 << 20)
            socket_ca = AiterCA(sockets[rank // 4], dev, max_size=buf_size)
            pair_ca = AiterCA(cross[rank % 4], dev, max_size=buf_size)
            ok = not any(
                c.disabled or getattr(c, "_fly_oneshot", None) is None
                for c in (socket_ca, pair_ca)
            )
        except Exception:
            logger.warning(
                "HierarchicalCustomAllReduce: AITER custom all-reduce unavailable",
                exc_info=True,
            )
            ok = False

        flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
        if flag.item():
            self._socket_ca = socket_ca
            self._pair_ca = pair_ca
            self.disabled = False
            logger.info_once(
                "Hierarchical small all-reduce (AITER one-shot 4 + 2) enabled "
                "for %d <= bytes < %d",
                min_bytes,
                max_bytes,
                scope="global",
            )

    def should_all_reduce(self, inp: torch.Tensor) -> bool:
        if self.disabled or not inp.is_contiguous():
            return False
        if inp.dtype not in _SUPPORTED_DTYPES:
            return False
        nbytes = inp.numel() * inp.element_size()
        if not (self._min_bytes <= nbytes < self._max_bytes):
            return False
        # Both laps must take the FlyDSL one-shot kernel; the sub-groups'
        # fallback kernels are slower than the flat 8-rank path.
        assert self._socket_ca is not None and self._pair_ca is not None
        return self._socket_ca._should_fly_oneshot(
            inp, True, False
        ) and self._pair_ca._should_fly_oneshot(inp, True, False)

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor | None:
        assert self._socket_ca is not None and self._pair_ca is not None
        out = self._socket_ca.custom_all_reduce(inp)
        if out is not None:
            out = self._pair_ca.custom_all_reduce(out)
        return out
