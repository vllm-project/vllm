# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PP communication backends: the transport of a stage's intermediate tensors to
the next stage (NCCL, or an alternative selected by `VLLM_PP_TRANSPORT`), and the
last stage's per-step broadcasts to the earlier stages."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, ClassVar

import torch

import vllm.envs as envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.parallel_state import GroupCoordinator, Handle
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

    # Its `VLLM_PP_TRANSPORT` value.
    name: ClassVar[str]

    @abstractmethod
    def send(self, tensors: dict, pp_group: "GroupCoordinator") -> None:
        """Send this step's outputs to the next stage. Work queued on the
        current stream after the next `wait_sends` may overwrite `tensors`."""

    @abstractmethod
    def recv(self, pp_group: "GroupCoordinator") -> "IntermediateTensors":
        """Receive this step's inputs from the previous stage."""

    def wait_sends(self) -> None:
        """Order this rank's sends that may still read their tensors before the
        work queued next on the current stream."""
        return None


class NcclTransport(PPTransport):
    """`PPTransport` over the PP group's own send/recv (NCCL, or the platform's
    equivalent), with each TP rank sending a slice of the tensors that the next
    stage all-gathers."""

    name = "nccl"

    def __init__(self, persistent: Mapping[str, torch.Tensor] | None) -> None:
        # What a non-first rank receives into; checked on every receive.
        self.recv_specs = {} if persistent is None else row_specs(persistent)
        # Device handles of the last send. The GroupCoordinator reaps its
        # metadata handle.
        self.send_work: list[Handle] = []

    def wait_sends(self) -> None:
        for handle in self.send_work:
            handle.wait()
        self.send_work = []

    def send(self, tensors: dict, pp_group: "GroupCoordinator") -> None:
        from vllm.distributed.parallel_state import get_tp_group

        handles = pp_group.isend_tensor_dict(tensors, all_gather_group=get_tp_group())
        self.send_work = handles[1:]

    def recv(self, pp_group: "GroupCoordinator") -> "IntermediateTensors":
        from vllm.distributed.parallel_state import get_tp_group
        from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors

        tensors, handles, postprocess = pp_group.irecv_tensor_dict(
            all_gather_group=get_tp_group()
        )
        assert tensors is not None
        # After the postprocessing that all-gathers and reshapes the tensors.
        postprocess.append(
            partial(check_intermediate_tensors, tensors, self.recv_specs)
        )
        return AsyncIntermediateTensors(
            tensors, comm_handles=handles, comm_postprocess=postprocess
        )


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
    """Collective over the PP group. Returns None without PP, and NCCL under
    "nccl", under "auto" on ROCm, or under "auto" when copy engines are not
    usable on some rank; every rank makes the same choice.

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
    tensors = None if persistent is None else persistent.tensors
    mode = envs.VLLM_PP_TRANSPORT
    if mode == "nccl":
        return NcclTransport(tensors)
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
        return NcclTransport(tensors)

    try:
        transport = CopyEngineTransport(
            vllm_config,
            pp_group,
            tensors,
            # The standalone CPU runner's PP handler has no broadcasts.
            getattr(pp_handler, "broadcast_specs", {}),
        )
    except CopyEngineUnavailable as e:
        if mode == "copy_engine":
            raise
        logger.info_once("PP transport: NCCL (%s)", e)
        return NcclTransport(tensors)
    if pp_handler is not None:
        pp_handler.broadcasts.update(transport.broadcasts)
    logger.info_once(
        "PP transport: copy engines (broadcasts: %s)",
        ", ".join(transport.broadcasts) or "none",
    )
    return transport
