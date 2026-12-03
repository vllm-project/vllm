# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sending a PP stage's intermediate tensors to the next stage, over NCCL or the
alternatives selected by `VLLM_PP_TRANSPORT`."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.parallel_state import GroupCoordinator, Handle
    from vllm.sequence import IntermediateTensors

logger = init_logger(__name__)


@dataclass(frozen=True)
class IntermediateTensorSpec:
    """An intermediate tensor a PP stage receives: its dtype and per-token shape,
    and whether its rows are sharded across tensor-parallel ranks (sequence
    parallel) instead of held whole by each of them."""

    dtype: torch.dtype
    shape: tuple[int, ...]
    sequence_parallel: bool = False


def intermediate_tensor_specs(
    tensors: "IntermediateTensors",
) -> dict[str, IntermediateTensorSpec]:
    return {
        k: IntermediateTensorSpec(
            t.dtype, tuple(t.shape[1:]), k in tensors.sequence_parallel
        )
        for k, t in tensors.items()
    }


def check_intermediate_tensors(
    tensors: Mapping[str, torch.Tensor], expected: Mapping[str, IntermediateTensorSpec]
) -> None:
    """Raise unless `tensors` match the receiving stage's intermediate tensors in
    keys, dtypes and per-token shapes, which every PP transport requires.
    Otherwise the copy into them would silently drop, cast or broadcast
    values."""
    actual = {k: (t.dtype, tuple(t.shape[1:])) for k, t in tensors.items()}
    if actual != {k: (s.dtype, s.shape) for k, s in expected.items()}:
        raise RuntimeError(
            f"PP intermediate tensors {actual} do not match the receiving "
            f"stage's {dict(expected)}. Declare them in the model's "
            "make_empty_intermediate_tensors."
        )


class PPTransport(ABC):
    """One rank's side of its PP stage boundaries."""

    @abstractmethod
    def send(self, tensors: dict, pp_group: "GroupCoordinator") -> None:
        """Send this step's outputs to the next stage."""

    @abstractmethod
    def recv(self, pp_group: "GroupCoordinator") -> "IntermediateTensors":
        """Receive this step's inputs from the previous stage."""

    def wait_sends(self) -> None:  # noqa: B027
        """Wait until this rank's earlier sends no longer read their tensors."""


class NcclTransport(PPTransport):
    """`PPTransport` over the PP group's own send and receive. Each TP rank
    sends its rows of a sequence-parallel tensor, and a slice of any other
    tensor, which the next stage all-gathers."""

    def __init__(
        self, pp_group: "GroupCoordinator", persistent: "IntermediateTensors | None"
    ):
        # Every stage's intermediate tensors, as its model declares them.
        specs: list[dict[str, IntermediateTensorSpec] | None] = [None] * (
            pp_group.world_size
        )
        torch.distributed.all_gather_object(
            specs,
            None if persistent is None else intermediate_tensor_specs(persistent),
            group=pp_group.cpu_group,
        )
        rank = pp_group.rank_in_group
        self.send_specs = {} if pp_group.is_last_rank else specs[rank + 1] or {}
        # Sequence-parallel tensors go between matching TP ranks whole.
        self.send_all_gather = {
            k: False for k, s in self.send_specs.items() if s.sequence_parallel
        }
        self.recv_all_gather = {
            k: False for k, s in (specs[rank] or {}).items() if s.sequence_parallel
        }
        # Device handles of the last send; the GroupCoordinator reaps its
        # metadata handle.
        self.send_work: list["Handle"] = []

    def wait_sends(self) -> None:
        for handle in self.send_work:
            handle.wait()
        self.send_work = []

    def send(self, tensors: dict, pp_group: "GroupCoordinator") -> None:
        from vllm.distributed.parallel_state import get_tp_group

        check_intermediate_tensors(tensors, self.send_specs)
        handles = pp_group.isend_tensor_dict(
            tensors,
            all_gather_group=get_tp_group(),
            all_gather_tensors=self.send_all_gather,
        )
        self.send_work = handles[1:]

    def recv(self, pp_group: "GroupCoordinator") -> "IntermediateTensors":
        from vllm.distributed.parallel_state import get_tp_group
        from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors

        tensors, handles, postprocess = pp_group.irecv_tensor_dict(
            all_gather_group=get_tp_group(), all_gather_tensors=self.recv_all_gather
        )
        assert tensors is not None
        return AsyncIntermediateTensors(
            tensors, comm_handles=handles, comm_postprocess=postprocess
        )


def create_pp_transport(
    vllm_config: "VllmConfig", persistent: "IntermediateTensors | None"
) -> PPTransport | None:
    """Collective over the PP group. Returns None without PP, and NCCL under
    "nccl", under "auto" on ROCm, or under "auto" when copy engines are not
    usable on some rank; every rank makes the same choice.

    Args:
        vllm_config: The engine config.
        persistent: The model runner's persistent intermediate tensors (non-first
            ranks), which received tensors are copied into.

    """
    from vllm.distributed.parallel_state import get_pp_group

    pp_group = get_pp_group()
    if pp_group.world_size == 1:
        return None
    mode = envs.VLLM_PP_TRANSPORT
    if mode == "nccl":
        return NcclTransport(pp_group, persistent)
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
        return NcclTransport(pp_group, persistent)

    try:
        transport = CopyEngineTransport(
            vllm_config, pp_group, None if persistent is None else persistent.tensors
        )
    except CopyEngineUnavailable as e:
        if mode == "copy_engine":
            raise
        logger.info_once("PP transport: NCCL (%s)", e)
        return NcclTransport(pp_group, persistent)
    logger.info_once("PP transport: copy engines")
    return transport
