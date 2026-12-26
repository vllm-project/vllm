# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PP communication backends: the transport of a stage's intermediate tensors to
the next stage (NCCL, or an alternative selected by `VLLM_PP_TRANSPORT`), and the
last stage's per-step broadcasts to the earlier stages."""

import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.sequence import IntermediateTensors

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.parallel_state import GroupCoordinator, Handle
    from vllm.v1.worker.gpu.pp_utils import PPHandler

logger = init_logger(__name__)


@dataclass(frozen=True)
class IntermediateTensorSpec:
    """An intermediate tensor a PP stage receives: its dtype and per-token shape,
    and whether its rows are sharded across tensor-parallel ranks (sequence
    parallel) instead of held whole by each of them."""

    dtype: torch.dtype
    row_shape: tuple[int, ...]
    sequence_parallel: bool


def intermediate_tensor_specs(
    persistent: IntermediateTensors | None, sequence_parallel: frozenset[str]
) -> dict[str, IntermediateTensorSpec]:
    """The specs of a stage's persistent intermediate tensors (none on the first
    stage), of which those named in `sequence_parallel` are sharded."""
    if persistent is None:
        return {}
    return {
        k: IntermediateTensorSpec(t.dtype, tuple(t.shape[1:]), k in sequence_parallel)
        for k, t in persistent.items()
    }


def check_intermediate_tensors(
    tensors: Mapping[str, torch.Tensor], expected: Mapping[str, IntermediateTensorSpec]
) -> None:
    """Raise unless `tensors` match the receiving stage's intermediate tensors in
    keys, dtypes and per-token shapes, which every PP transport requires.
    Otherwise the copy into them would silently drop, cast or broadcast
    values."""
    actual = {k: (t.dtype, tuple(t.shape[1:])) for k, t in tensors.items()}
    if actual != {k: (s.dtype, s.row_shape) for k, s in expected.items()}:
        raise RuntimeError(
            f"PP intermediate tensors {actual} do not match the receiving "
            f"stage's {dict(expected)}. Declare them in the model's "
            "make_empty_intermediate_tensors."
        )


class AsyncIntermediateTensors(IntermediateTensors):
    """IntermediateTensors with lazy comm synchronization"""

    def __init__(
        self,
        tensors: dict[str, torch.Tensor],
        comm_handles: "list[Handle] | None" = None,
        comm_postprocess: list[Callable[[], None]] | None = None,
    ) -> None:
        super().__init__(tensors)
        self._comm_handles = comm_handles
        self._comm_postprocess = comm_postprocess
        self._comm_waited = False

    def wait_for_comm(self) -> None:
        if self._comm_waited:
            return
        if self._comm_handles:
            for handle in self._comm_handles:
                handle.wait()
        if self._comm_postprocess:
            for fn in self._comm_postprocess:
                fn()
        self._comm_waited = True

    def __getattribute__(self, name: str):
        # ensure `.tensors` is ready before use
        if name == "tensors" and not object.__getattribute__(self, "_comm_waited"):
            object.__getattribute__(self, "wait_for_comm")()
        return object.__getattribute__(self, name)


class PPTransport(ABC):
    """One rank's side of its PP stage boundaries."""

    @abstractmethod
    def send(self, tensors: dict, pp_group: "GroupCoordinator") -> None:
        """Send this step's outputs to the next stage."""

    @abstractmethod
    def recv(self, pp_group: "GroupCoordinator") -> IntermediateTensors:
        """Receive this step's inputs from the previous stage."""

    def wait_sends(self) -> None:  # noqa: B027
        """Wait until this rank's earlier sends no longer read their tensors."""


class NcclTransport(PPTransport):
    """`PPTransport` over the PP group's own send and receive. Each TP rank
    sends its rows of a sequence-parallel tensor, and a slice of any other
    tensor, which the next stage all-gathers."""

    def __init__(
        self,
        pp_group: "GroupCoordinator",
        recv_specs: dict[str, IntermediateTensorSpec],
    ):
        # Every stage's intermediate tensors, as its model declares them.
        specs: list[dict[str, IntermediateTensorSpec]] = [{}] * pp_group.world_size
        torch.distributed.all_gather_object(specs, recv_specs, group=pp_group.cpu_group)
        rank = pp_group.rank_in_group
        self.send_specs = {} if pp_group.is_last_rank else specs[rank + 1]
        # Sequence-parallel tensors go between matching TP ranks whole.
        self.send_all_gather = {
            k: False for k, s in self.send_specs.items() if s.sequence_parallel
        }
        self.recv_all_gather = {
            k: False for k, s in specs[rank].items() if s.sequence_parallel
        }
        # Device handles of the last send; the GroupCoordinator reaps its
        # metadata handle.
        self.send_work: list[Handle] = []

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

    def recv(self, pp_group: "GroupCoordinator") -> IntermediateTensors:
        from vllm.distributed.parallel_state import get_tp_group

        tensors, handles, postprocess = pp_group.irecv_tensor_dict(
            all_gather_group=get_tp_group(), all_gather_tensors=self.recv_all_gather
        )
        assert tensors is not None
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

    def can_defer_recv(self) -> bool:
        """Whether the next `recv` may be posted after the last rank's sends of
        later steps."""
        return False


def _broadcast(tensor: torch.Tensor, group: "GroupCoordinator") -> None:
    """Broadcast from the last PP rank through the PP group's
    `sibling_broadcast()`, so a `pp_group_cls` that carries the inter-stage
    tensors over its own transport can carry these too."""
    from vllm.distributed import parallel_state

    src = group.world_size - 1
    pp_group = parallel_state._PP
    if pp_group is None:
        group.broadcast(tensor, src=src)
    else:
        pp_group.sibling_broadcast(tensor, src=src, group=group)


class NcclBroadcast(PPBroadcast):
    """`PPBroadcast` over the PP broadcast group."""

    def __init__(self, specs: dict[str, BroadcastSpec], device: torch.device) -> None:
        self.device = device
        self.dtypes = {k: dtype for k, (dtype, _) in specs.items()}
        # The device group of the last `recv`, which a platform may re-create.
        self._recv_group: weakref.ref[torch.distributed.ProcessGroup] | None = None

    def can_defer_recv(self) -> bool:
        from vllm.distributed.parallel_state import get_pp_broadcast_group

        # CPU and XPU broadcasts block the host and must precede the next send.
        # The first receive on a device group initializes its communicator;
        # deferring it can block an activation send on a peer that has not
        # joined yet.
        group = get_pp_broadcast_group().device_group
        received = self._recv_group is not None and self._recv_group() is group
        return self.device.type not in ("cpu", "xpu") and received

    def send(self, tensors: dict[str, torch.Tensor]) -> None:
        from vllm.distributed.parallel_state import get_pp_broadcast_group

        group = get_pp_broadcast_group()
        for t in tensors.values():
            _broadcast(t.contiguous(), group)

    def recv(self, shapes: dict[str, tuple[int, ...]]) -> dict[str, torch.Tensor]:
        from vllm.distributed.parallel_state import get_pp_broadcast_group

        group = get_pp_broadcast_group()
        self._recv_group = weakref.ref(group.device_group)
        out = {
            k: torch.empty(shape, dtype=self.dtypes[k], device=self.device)
            for k, shape in shapes.items()
        }
        for t in out.values():
            _broadcast(t, group)
        return out


def create_pp_transport(
    vllm_config: "VllmConfig",
    persistent: IntermediateTensors | None,
    pp_handler: "PPHandler | None" = None,
) -> PPTransport | None:
    """Collective over the PP group. Returns None without PP, and NCCL under
    "nccl", under "auto" on ROCm, or under "auto" when copy engines are not
    usable on some rank; every rank makes the same choice. "mori_io" is never
    chosen automatically.

    Args:
        vllm_config: The engine config.
        persistent: The model runner's persistent intermediate tensors (non-first
            ranks), which received tensors are copied into.
        pp_handler: The model runner's PP handler, which knows which of them are
            sequence parallel, and whose broadcasts are moved to the transport
            where it can carry them.

    """
    from vllm.distributed.parallel_state import get_pp_group

    pp_group = get_pp_group()
    if pp_group.world_size == 1:
        return None
    # The standalone CPU runner's PP handler has neither a layout nor broadcasts.
    specs = intermediate_tensor_specs(
        persistent, getattr(pp_handler, "sequence_parallel", frozenset())
    )
    mode = envs.VLLM_PP_TRANSPORT
    if mode == "nccl":
        return NcclTransport(pp_group, specs)
    if mode == "mori_io":
        from vllm.distributed.pp_transport.mori_io import MoriIOTransport

        return MoriIOTransport(pp_group, persistent, specs)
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
        return NcclTransport(pp_group, specs)

    try:
        transport = CopyEngineTransport(
            vllm_config,
            pp_group,
            persistent,
            specs,
            getattr(pp_handler, "broadcast_specs", {}),
        )
    except CopyEngineUnavailable as e:
        if mode == "copy_engine":
            raise
        logger.info_once("PP transport: NCCL (%s)", e)
        return NcclTransport(pp_group, specs)
    if pp_handler is not None:
        pp_handler.broadcasts.update(transport.broadcasts)
    logger.info_once(
        "PP transport: copy engines (broadcasts: %s)",
        ", ".join(transport.broadcasts) or "none",
    )
    return transport
