# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PP communication backends: the transport of a stage's intermediate tensors to
the next stage (NCCL, or an alternative selected by `VLLM_PP_TRANSPORT`), and the
last stage's per-step broadcasts to the earlier stages."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from contextlib import nullcontext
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

    def prepare_next_step(self) -> None:
        """Protect reusable model storage before the next forward."""
        self.wait_sends()

    def drain(self) -> None:
        """Finish transport work before sleep or shutdown."""
        self.wait_sends()


class NcclTransport(PPTransport):
    """`PPTransport` over the PP group's own send and receive. Each TP rank
    sends its rows of a sequence-parallel tensor, and a slice of any other
    tensor, which the next stage all-gathers."""

    def __init__(
        self,
        pp_group: "GroupCoordinator",
        recv_specs: dict[str, IntermediateTensorSpec],
        max_num_tokens: int = 0,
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
        self.sender = None
        self.recv_stream = None
        self.recv_work: list[Handle] = []
        from vllm.platforms import current_platform

        if current_platform.is_cuda() and not pp_group.is_first_rank:
            self.recv_stream = torch.cuda.Stream(device=pp_group.device)
        if current_platform.is_cuda() and not pp_group.is_last_rank:
            from vllm.distributed.parallel_state import get_tp_group
            from vllm.distributed.pp_transport.nccl_sender import BufferedPPSender

            self.sender = BufferedPPSender(
                pp_group.device,
                self.send_specs,
                max_num_tokens,
                get_tp_group().world_size,
            )

    def prepare_next_step(self) -> None:
        if self.sender is None or self.send_work:
            self.wait_sends()

    def wait_sends(self) -> None:
        if self.sender is not None:
            self.sender.drain()
        for handle in self.send_work:
            handle.wait()
        self.send_work = []

    def send(self, tensors: dict, pp_group: "GroupCoordinator") -> None:
        from vllm.distributed.parallel_state import get_tp_group

        check_intermediate_tensors(tensors, self.send_specs)
        if self.sender is not None and all(t.is_cuda for t in tensors.values()):
            self.sender.send(
                tensors,
                lambda staged: pp_group.isend_tensor_dict(
                    staged,
                    all_gather_group=get_tp_group(),
                    all_gather_tensors=self.send_all_gather,
                ),
            )
            return
        self.wait_sends()
        handles = pp_group.isend_tensor_dict(
            tensors,
            all_gather_group=get_tp_group(),
            all_gather_tensors=self.send_all_gather,
        )
        self.send_work = handles[1:]

    def drain(self) -> None:
        self.wait_sends()
        if self.recv_stream is not None:
            with torch.cuda.stream(self.recv_stream):
                for handle in self.recv_work:
                    handle.wait()
            self.recv_stream.synchronize()
            self.recv_work = []

    def recv(self, pp_group: "GroupCoordinator") -> IntermediateTensors:
        from vllm.distributed.parallel_state import get_tp_group

        # Submission must not inherit the preceding forward's compute-stream tail.
        with (
            torch.cuda.stream(self.recv_stream)
            if self.recv_stream is not None
            else nullcontext()
        ):
            tensors, handles, postprocess = pp_group.irecv_tensor_dict(
                all_gather_group=get_tp_group(), all_gather_tensors=self.recv_all_gather
            )
        assert tensors is not None
        if self.recv_stream is not None:
            self.recv_work = handles

            def retain_inputs() -> None:
                for tensor in tensors.values():
                    if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                        tensor.record_stream(torch.cuda.current_stream(tensor.device))

            # Retain the original slices before TP reconstruction replaces them.
            postprocess.insert(0, retain_inputs)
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
    persistent: IntermediateTensors | None,
    pp_handler: "PPHandler | None" = None,
) -> PPTransport | None:
    """Collective over the PP group. Returns None without PP, and NCCL under
    "nccl", under "auto" on ROCm, or under "auto" when copy engines are not
    usable on some rank; every rank makes the same choice.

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
    max_num_tokens = getattr(
        getattr(vllm_config, "scheduler_config", None), "max_num_batched_tokens", 0
    )
    if mode == "nccl":
        return NcclTransport(pp_group, specs, max_num_tokens)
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
        return NcclTransport(pp_group, specs, max_num_tokens)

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
        return NcclTransport(pp_group, specs, max_num_tokens)
    if pp_handler is not None:
        pp_handler.broadcasts.update(transport.broadcasts)
    logger.info_once(
        "PP transport: copy engines (broadcasts: %s)",
        ", ".join(transport.broadcasts) or "none",
    )
    return transport
