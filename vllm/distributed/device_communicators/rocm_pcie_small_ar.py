# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tiny-message TP2 all-reduce over PCIe peer memory (gfx1201).

The backend is opt-in with ``VLLM_ROCM_USE_PCIE_SMALL_AR=1`` and only handles
contiguous bf16 tensors with 1..4096 elements (at most 8 KiB) on a two-rank
ROCm TP group. Larger tensors and other dtypes fall through to the regular
all-reduce backends, so prefill and unsupported shapes keep their existing path.
"""

import contextlib
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs  # noqa: F401 - env flag gates the backend
from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_PCIE_SMALL_AR_MAX_ELEMS = 4096
_PCIE_SMALL_AR_ALIGN = 8
_PCIE_SMALL_AR_WARMUP_ELEMS = 8


class RocmPcieSmallAllReduce:
    """Single-block PCIe peer-memory all-reduce for tiny bf16 tensors."""

    _ptr = 0

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
    ) -> None:
        self.disabled = True
        self._ptr = 0
        self.group = group
        self.rank = 0
        self.world_size = 0
        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        assert isinstance(device, torch.device)
        self.device = device

        if not current_platform.is_rocm():
            logger.debug("RocmPcieSmallAllReduce is only available on ROCm.")
            return
        if not self._is_gfx1201(device):
            logger.debug(
                "RocmPcieSmallAllReduce is only enabled on gfx1201, got %s.",
                self._arch_name(device),
            )
            return
        if dist.get_backend(group) == dist.Backend.NCCL:
            logger.warning(
                "RocmPcieSmallAllReduce needs a non-NCCL CPU group for IPC "
                "handle exchange."
            )
            return
        if dist.get_world_size(group=group) != 2:
            logger.debug(
                "RocmPcieSmallAllReduce supports world_size 2 only, got %d.",
                dist.get_world_size(group=group),
            )
            return
        if not hasattr(ops, "init_pcie_small_ar"):
            logger.warning(
                "RocmPcieSmallAllReduce was requested but this build has no "
                "pcie_small_ar ops."
            )
            return

        try:
            with torch.accelerator.device_index(self.device.index):
                self.rank = dist.get_rank(group=group)
                self.world_size = dist.get_world_size(group=group)
                self._ptr = ops.init_pcie_small_ar(self.rank, self.world_size)
                handle = ops.pcie_small_ar_get_handle(self._ptr)
                handles: list[Any] = [None] * self.world_size
                dist.all_gather_object(handles, handle, group=group)
                ops.pcie_small_ar_open_handles(self._ptr, handles)
                # The first launch after hipIpcOpenMemHandle may read zeros on
                # one rank. Absorb it here so the first real all-reduce is
                # correct; graph capture only sees the real launches.
                warmup = torch.zeros(
                    _PCIE_SMALL_AR_WARMUP_ELEMS,
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                ops.pcie_small_ar_all_reduce(
                    self._ptr, warmup, torch.empty_like(warmup)
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("RocmPcieSmallAllReduce initialization failed: %s", exc)
            self.destroy()
            return

        self.disabled = False

    @staticmethod
    def _arch_name(device: torch.device) -> str:
        try:
            index = (
                device.index
                if device.index is not None
                else torch.accelerator.current_device_index()
            )
            return str(torch.cuda.get_device_properties(index).gcnArchName)
        except Exception:  # noqa: BLE001
            return ""

    @classmethod
    def _is_gfx1201(cls, device: torch.device) -> bool:
        return "gfx1201" in cls._arch_name(device)

    def should_use(self, inp: torch.Tensor) -> bool:
        if self.disabled:
            return False
        if not inp.is_cuda or inp.dtype != torch.bfloat16:
            return False
        if not inp.is_contiguous():
            return False
        numel = inp.numel()
        return (
            0 < numel <= _PCIE_SMALL_AR_MAX_ELEMS and numel % _PCIE_SMALL_AR_ALIGN == 0
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(inp)
        ops.pcie_small_ar_all_reduce(self._ptr, inp, out)
        return out

    def destroy(self) -> None:
        if getattr(self, "_ptr", 0):
            with contextlib.suppress(Exception):
                ops.pcie_small_ar_destroy(self._ptr)
            self._ptr = 0
        self.disabled = True

    def __del__(self) -> None:
        self.destroy()
