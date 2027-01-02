# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Peer-visible CUDA scratch whose virtual addresses survive checkpointing."""

from collections.abc import Callable
from contextlib import ExitStack
from typing import Any

import torch
import torch.distributed as dist

from vllm.utils.extensible_tensor import uint8_tensor_from_ptr
from vllm.utils.math_utils import round_up
from vllm.utils.vmm_driver import MEM_HANDLE_TYPE_FABRIC, CudaVmmDriver, get_vmm_driver


class CheckpointBuffer:
    """DeepGEMM symmetric buffer base for an NVLink fabric group.

    CUDA graphs embed *every* peer pointer. Keep one reservation per rank
    while prepared, but drop all mappings and handles, including our own.
    Only scratch may use this base: restore starts from zero.
    """

    device: int
    driver: CudaVmmDriver
    size: int
    buffer_ptrs: list[int]
    buffer: torch.Tensor

    def __init__(
        self,
        group: dist.ProcessGroup,
        cpu_group: dist.ProcessGroup,
        layout: tuple,
        get_size: Callable[[], int],
    ):
        self.group = group
        self.cpu_group = cpu_group
        self.layout = layout
        self._reservation = 0
        self._mappings: ExitStack | None = None
        self._prepared = False

        def describe() -> tuple:
            ranks = dist.get_process_group_ranks(group)
            if (
                group.rank() != cpu_group.rank()
                or ranks != dist.get_process_group_ranks(cpu_group)
                or group.size() < 2
            ):
                raise ValueError("Mismatched CPU and device groups")
            return tuple(ranks), get_size()

        descriptions = self._collect("describe", describe)
        if len(set(descriptions)) != 1:
            raise ValueError("Inconsistent MegaMoE allocation sizes")
        _, num_bytes = descriptions[0]

        def reserve() -> int:
            driver = get_vmm_driver()
            if not isinstance(driver, CudaVmmDriver) or num_bytes <= 0:
                raise ValueError("Expected a nonempty CUDA workspace")
            self.device = torch.accelerator.current_device_index()
            driver.ensure_context(self.device)
            self.driver = driver
            self.size = round_up(
                num_bytes, driver.granularity(self.device, MEM_HANDLE_TYPE_FABRIC)
            )
            self._reservation = driver.reserve(self.size * group.size())
            self.buffer_ptrs = [
                self._reservation + rank * self.size for rank in range(group.size())
            ]
            self.buffer = uint8_tensor_from_ptr(
                self.buffer_ptrs[group.rank()], num_bytes, self.device
            ).view(torch.int8)
            return self.size

        try:
            if len(set(self._collect("reserve", reserve))) != 1:
                raise ValueError("Inconsistent MegaMoE allocation sizes")
            self._prepared = True
            self.checkpoint_restore()
        except BaseException:
            self.close()
            raise

    @property
    def handle(self) -> "CheckpointBuffer":
        return self

    def _collect(self, operation: str, fn: Callable[[], Any]) -> list[Any]:
        # Report local failures *before* any peer can enter the next collective
        # or use a partially mapped workspace. Never log exported handles.
        value = error = None
        try:
            value = fn()
        except Exception as exc:
            error = type(exc).__name__
        results: list[Any] = [None] * self.cpu_group.size()
        phase = operation, self.layout
        dist.all_gather_object(results, (phase, value, error), group=self.cpu_group)
        for rank, (other, _, failure) in enumerate(results):
            if other != phase:
                raise ValueError("Inconsistent MegaMoE phase or layout")
            if failure is not None:
                raise RuntimeError(
                    f"MegaMoE {operation} failed on rank {rank}: {failure}"
                )
        return [v for _, v, _ in results]

    def bind(self, create: Callable[[], Any]) -> Any:
        """Publish the workspace only after all ranks verified the external base."""
        workspace = None

        def bind_views() -> None:
            nonlocal workspace
            workspace = create()
            if workspace.handle is not self or workspace.buffer is not self.buffer:
                raise RuntimeError("DeepGEMM did not reuse the provided base")

        try:
            self._collect("bind", bind_views)
            return workspace
        except BaseException:
            self.close()
            raise

    def checkpoint_prepare(self) -> None:
        def drain() -> None:
            if self._mappings is None:
                raise RuntimeError("MegaMoE buffer is not mapped")
            torch.accelerator.synchronize(self.device)

        # No rank may drop its storage while a peer kernel still uses it.
        self._collect("drain", drain)
        assert self._mappings is not None
        mappings, self._mappings = self._mappings, None
        self._collect("unmap", mappings.close)
        self._prepared = True

    def checkpoint_restore(self) -> None:
        driver = self.driver
        rank = self.group.rank()
        local: int

        def allocate() -> bytes:
            nonlocal local
            if not self._prepared or not self._reservation:
                raise RuntimeError("MegaMoE buffer is not prepared")
            self._prepared = False
            local = driver.create_fabric(self.size, self.device)
            handles.callback(driver.release, local)
            return driver.export_fabric(local)

        def map_peers() -> None:
            for peer, addr in enumerate(self.buffer_ptrs):
                handle = local
                if peer != rank:
                    handle = driver.import_fabric(exports[peer])
                    handles.callback(driver.release, handle)
                driver.map(addr, self.size, handle)
                mappings.callback(driver.unmap, addr, self.size)
                driver.set_access(addr, self.size, self.device)
            handles.close()  # The mappings retain references to the allocations.
            # The layer can be initialized under inference_mode, while the
            # worker's checkpoint RPC runs outside it.
            with torch.inference_mode():
                self.buffer.zero_()
            torch.accelerator.synchronize(self.device)

        with ExitStack() as handles, ExitStack() as mappings:
            exports = self._collect("allocate", allocate)
            self._collect("map", map_peers)
            self._mappings = mappings.pop_all()

    def close(self) -> None:
        if self._mappings is not None:
            self._mappings.close()
            self._mappings = None
        if self._reservation:
            self.driver.free_reserved(
                self._reservation, self.size * len(self.buffer_ptrs)
            )
            self._reservation = 0
