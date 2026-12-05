# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PP communication backends: the transport of a stage's intermediate tensors to
the next stage (NCCL, or an alternative selected by `VLLM_PP_TRANSPORT`), and the
last stage's per-step broadcasts to the earlier stages."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.sequence import IntermediateTensors
    from vllm.v1.worker.gpu.pp_utils import PPHandler

logger = init_logger(__name__)

# A received tensor's dtype and per-token shape.
RowSpec = tuple[torch.dtype, tuple[int, ...]]


def row_specs(tensors: Mapping[str, torch.Tensor]) -> dict[str, RowSpec]:
    return {k: (t.dtype, tuple(t.shape[1:])) for k, t in tensors.items()}


def check_intermediate_tensors(
    tensors: Mapping[str, torch.Tensor], expected: Mapping[str, RowSpec]
) -> None:
    """Raise unless `tensors` match the receiving stage's persistent intermediate
    tensors in keys, dtypes and per-token shapes, which every PP transport
    requires. Otherwise the copy into them would silently drop, cast or
    broadcast values."""
    actual = row_specs(tensors)
    if actual != expected:
        raise RuntimeError(
            f"PP intermediate tensors {actual} do not match the receiving "
            f"stage's {dict(expected)}. Declare them in the model's "
            "make_empty_intermediate_tensors."
        )


class PPTransport(ABC):
    """One rank's side of its PP stage boundaries."""

    @abstractmethod
    def send(self, tensors: dict, pp_group: "GroupCoordinator") -> None:
        """Send this step's outputs to the next stage. The caller may
        overwrite `tensors` once this returns."""

    @abstractmethod
    def recv(self, pp_group: "GroupCoordinator") -> "IntermediateTensors":
        """Receive this step's inputs from the previous stage."""


# A broadcast tensor's dtype and maximum number of elements.
BroadcastSpec = tuple[torch.dtype, int]


class PPBroadcast(ABC):
    """The last PP rank's per-step broadcast to the other ranks of its PP chain.
    All ranks call it on the same steps with the same keys, in the same order;
    the work is queued on the current stream."""

    @abstractmethod
    def send(self, tensors: dict[str, torch.Tensor]) -> None:
        """Last rank: broadcast this step's `tensors`."""

    @abstractmethod
    def recv(self, shapes: dict[str, tuple[int, ...]]) -> dict[str, torch.Tensor]:
        """Other ranks: receive this step's tensors into new ones of `shapes`."""


class NcclBroadcast(PPBroadcast):
    """`PPBroadcast` over a device process group."""

    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        src: int,
        specs: dict[str, BroadcastSpec],
        device: torch.device,
    ) -> None:
        self.group, self.src, self.device = group, src, device
        self.dtypes = {k: dtype for k, (dtype, _) in specs.items()}

    def send(self, tensors: dict[str, torch.Tensor]) -> None:
        for t in tensors.values():
            torch.distributed.broadcast(t.contiguous(), src=self.src, group=self.group)

    def recv(self, shapes: dict[str, tuple[int, ...]]) -> dict[str, torch.Tensor]:
        out = {
            k: torch.empty(shape, dtype=self.dtypes[k], device=self.device)
            for k, shape in shapes.items()
        }
        for t in out.values():
            torch.distributed.broadcast(t, src=self.src, group=self.group)
        return out


def create_pp_transport(
    vllm_config: "VllmConfig",
    persistent: "IntermediateTensors | None",
    pp_handler: "PPHandler | None" = None,
) -> PPTransport | None:
    """Collective over the PP group. Returns None (send over NCCL) without PP,
    under "auto" on ROCm, or under "auto" when copy engines are not usable on
    some rank; every rank makes the same choice.

    Args:
        vllm_config: The engine config.
        persistent: The model runner's persistent intermediate tensors (non-first
            ranks), which received tensors are copied into.
        pp_handler: The model runner's PP handler, whose broadcasts are moved to
            the transport where it can carry them.

    """
    from vllm.distributed.parallel_state import get_pp_group

    pp_group = get_pp_group()
    if pp_group.world_size == 1:
        return None
    if vllm_config.scheduler_config.num_layer_groups > 1:
        # Layered prefill sends group activations itself so it can receive at the
        # producer's terminal group rather than at the next forward's start; the
        # copy-engine transport has no hook for that, so layered stays on NCCL
        # whatever VLLM_PP_TRANSPORT says.
        logger.info_once("PP transport: NCCL (layered prefill)")
        return None
    mode = envs.VLLM_PP_TRANSPORT
    assert mode in ("auto", "copy_engine")
    from vllm.distributed.pp_transport.copy_engine import (
        CopyEngineTransport,
        CopyEngineUnavailable,
    )
    from vllm.platforms import current_platform

    if mode == "auto" and current_platform.is_rocm():
        logger.info_once(
            "PP transport: NCCL (SDMA copy engines on ROCm are opt-in: "
            "VLLM_PP_TRANSPORT=copy_engine)"
        )
        return None

    try:
        transport = CopyEngineTransport(
            vllm_config,
            pp_group,
            None if persistent is None else persistent.tensors,
            # The standalone CPU runner's PP handler has no broadcasts.
            getattr(pp_handler, "broadcast_specs", {}),
        )
    except CopyEngineUnavailable as e:
        if mode == "copy_engine":
            raise
        logger.info_once("PP transport: NCCL (%s)", e)
        return None
    if pp_handler is not None:
        pp_handler.broadcasts.update(transport.broadcasts)
    logger.info_once(
        "PP transport: copy engines (broadcasts: %s)",
        ", ".join(transport.broadcasts) or "none",
    )
    return transport
