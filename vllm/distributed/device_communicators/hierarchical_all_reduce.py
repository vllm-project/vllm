# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact two-level all-reduce for gfx950 TP groups whose GPUs sit on several
CPU sockets with only PCIe between them (MI350P): reduce-scatter inside
each socket, all-reduce of the shard across the sockets, all-gather inside each
socket. Less traffic crosses the socket link than with a flat RCCL ring."""

import re
import socket
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger
from vllm.platforms import current_platform

from .pynccl import PyNcclCommunicator
from .pynccl_wrapper import NCCLLibrary

logger = init_logger(__name__)

# The default upper size limit, which bounds the per-call buffers of eager prefill.
MAX_BYTES = 192 * 1024 * 1024


def gpu_socket(device: torch.device) -> int | None:
    """The CPU socket (physical package) of the GPU's PCIe root, from sysfs: the
    GPU's NUMA node, then the package of that node's first CPU (a socket can
    hold several NUMA nodes). None when Linux does not tell."""
    props = torch.cuda.get_device_properties(device)
    try:
        bdf = (
            f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:"
            f"{props.pci_device_id:02x}.0"
        )
        node = int(Path(f"/sys/bus/pci/devices/{bdf}/numa_node").read_text())
        if node < 0:
            return None
        cpus = Path(f"/sys/devices/system/node/node{node}/cpulist").read_text()
        cpu = int(re.split("[-,]", cpus.strip())[0])
        package = f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id"
        return int(Path(package).read_text())
    except (AttributeError, OSError, ValueError):
        return None


def socket_groups(sockets: list[int | None]) -> list[list[int]] | None:
    """The group ranks per socket (each in rank order, sockets in the order of
    their first rank), given each rank's socket; None unless there are at
    least two sockets with the same number (at least two) of ranks each."""
    if None in sockets:
        return None
    groups: dict[int, list[int]] = {}
    for rank, s in enumerate(sockets):
        groups.setdefault(s, []).append(rank)
    layout = list(groups.values())
    sizes = {len(g) for g in layout}
    if len(layout) < 2 or len(sizes) != 1 or sizes.pop() < 2:
        return None
    return layout


def pcie_socket_layout(
    group: ProcessGroup, device: torch.device
) -> list[list[int]] | None:
    """The socket layout of `group`'s GPUs when they are gfx950 (MI350P) on one
    host, linked only over PCIe and spread evenly over two or more sockets;
    else None, also when the link query fails on any rank. The same on every
    rank. Collective over `group` (Gloo) on gfx950."""
    from vllm.platforms.rocm import on_gfx950, pcie_links_only

    if not on_gfx950():
        return None
    physical_id = current_platform.visible_device_id_to_physical_device_id(device.index)
    info = (socket.gethostname(), physical_id, gpu_socket(device))
    infos: list = [None] * dist.get_world_size(group)
    dist.all_gather_object(infos, info, group=group)
    hosts, physical_ids, sockets = zip(*infos)
    if len(set(hosts)) != 1:
        return None
    # The query can fail on some ranks only; a rank that skipped the collective
    # init of `HierarchicalAllReduce` would hang the others.
    links_ok: list = [None] * len(infos)
    dist.all_gather_object(links_ok, pcie_links_only(list(physical_ids)), group=group)
    if not all(links_ok):
        return None
    return socket_groups(list(sockets))


class HierarchicalAllReduce:
    """The two-level all-reduce of `group` (its Gloo group) over `layout` (group
    ranks per socket), for messages of `min_bytes` to `max_bytes` bytes. Both
    levels are PyNccl communicators, so it also runs inside CUDA graphs.
    Collective over `group`."""

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        layout: list[list[int]],
        min_bytes: int,
        max_bytes: int = MAX_BYTES,
    ):
        self.min_bytes = min_bytes
        self.max_bytes = max_bytes
        self.socket_size = len(layout[0])
        rank = dist.get_rank(group)
        my_socket = next(s for s, ranks in enumerate(layout) if rank in ranks)
        my_index = layout[my_socket].index(rank)
        # One communicator per socket and one across the sockets per index; the
        # first member of each mints its NCCL id.
        nccl = NCCLLibrary()
        minted = {}
        if my_index == 0:
            minted["socket", my_socket] = bytes(nccl.ncclGetUniqueId().internal)
        if my_socket == 0:
            minted["cross", my_index] = bytes(nccl.ncclGetUniqueId().internal)
        gathered: list = [None] * dist.get_world_size(group)
        dist.all_gather_object(gathered, minted, group=group)
        ids = {key: uid for part in gathered for key, uid in part.items()}
        self.socket_comm = PyNcclCommunicator.from_unique_id_bytes(
            ids["socket", my_socket], my_index, self.socket_size, device
        )
        self.cross_comm = PyNcclCommunicator.from_unique_id_bytes(
            ids["cross", my_index], my_socket, len(layout), device
        )
        self.disabled = self.socket_comm.disabled or self.cross_comm.disabled
        if not self.disabled:
            logger.info_once(
                "Hierarchical all-reduce (%d sockets x %d GPUs) for messages of "
                "at least %d bytes",
                len(layout),
                self.socket_size,
                min_bytes,
            )

    def should_use(self, input_: torch.Tensor) -> bool:
        nbytes = input_.numel() * input_.element_size()
        return (
            not self.disabled
            and self.min_bytes <= nbytes <= self.max_bytes
            and input_.numel() % self.socket_size == 0
            and input_.is_contiguous()
        )

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        flat = input_.view(-1)
        shard = torch.empty(
            flat.numel() // self.socket_size, dtype=flat.dtype, device=flat.device
        )
        self.socket_comm.reduce_scatter(shard, flat)
        self.cross_comm.all_reduce(shard, shard)
        out = torch.empty_like(input_)
        self.socket_comm.all_gather(out.view(-1), shard)
        return out

    def suspend(self) -> None:
        """Release both communicators' GPU memory (sleep mode); collective."""
        if not self.disabled:
            self.socket_comm.suspend()
            self.cross_comm.suspend()

    def resume(self) -> None:
        if not self.disabled:
            self.socket_comm.resume()
            self.cross_comm.resume()

    def destroy(self) -> None:
        if not self.disabled:
            self.socket_comm.destroy()
            self.cross_comm.destroy()
            self.disabled = True
