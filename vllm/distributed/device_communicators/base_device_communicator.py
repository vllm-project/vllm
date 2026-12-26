# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any
from weakref import WeakValueDictionary

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

logger = init_logger(__name__)


class Cache:
    def __init__(self):
        self._cache: WeakValueDictionary = WeakValueDictionary()
        self._lock = threading.RLock()  # Reentrant lock for thread safety

    def get_or_create(self, kwargs, func):
        # Create a hashable key from the kwargs
        key = tuple(sorted((k, v) for k, v in kwargs.items()))

        with self._lock:
            instance = self._cache.get(key)
            if instance is None:
                instance = func(**kwargs)
                self._cache[key] = instance
            return instance


class All2AllManagerBase:
    rank: int
    world_size: int

    def __init__(self, cpu_group, tcp_store_group=None):
        self.cpu_group = cpu_group
        self.tcp_store_group = tcp_store_group

        # compute some common properties
        from vllm.distributed.parallel_state import (
            get_dp_group,
            get_tp_group,
            in_the_same_node_as,
        )

        # all2all lives in ep group, which is merged from dp and tp group
        self.dp_group = get_dp_group()
        self.tp_group = get_tp_group()

        # no self.ep_group since self.ep_group is still in construction
        # when we create this object
        self.dp_rank = self.dp_group.rank_in_group
        self.dp_world_size = self.dp_group.world_size
        self.rank = cpu_group.rank()
        self.world_size = cpu_group.size()

        # all2all communication often has separate implementations for
        # intra-node and inter-node communication
        if tcp_store_group is None:
            self.internode = not all(in_the_same_node_as(cpu_group, source_rank=0))
        else:
            self.internode = not all(
                in_the_same_node_as(tcp_store_group, source_rank=0)
            )

        self.support_fault_tolerance = False

    def get_handle(self, kwargs):
        # get a handle for the all2all communication,
        # based on the kwargs.
        # different layers can have different configs,
        # e.g. one layer has hidden size 1024, another has 2048.
        # usually the underlying implementation caches the handle
        # and reuse it for the same config.
        raise NotImplementedError

    def dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        # Subclasses should either:
        # - implement handling for extra_tensors, or
        # - raise a clear error if extra_tensors is not supported.
        raise NotImplementedError

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        # Subclasses should either:
        # - implement handling for extra_tensors, or
        # - raise a clear error if extra_tensors is not supported.
        raise NotImplementedError

    def query_active_mask(self) -> torch.Tensor:
        """Return the all2all liveness mask for the EP ranks.

        Returns:
            An int32 device tensor where 0 marks a live rank and 1 marks a
            masked (dead/unreachable) rank.

        """
        raise NotImplementedError

    def query_fault(self) -> torch.Tensor:
        """Return a scalar bool tensor, True if a new fault appeared.

        Compares the current mask against the baseline recorded at the last
        recovery point.
        """
        raise NotImplementedError

    def clean_buffers(self) -> None:
        """Reset this rank's RDMA buffers and all2all mask state (rank-local).

        Post-fault cleanup: a dispatch/combine that hit a dead peer or timed
        out can leave partially-written or stale tokens in the RDMA receive
        buffer, so it is zeroed to stop the next forward from reading that
        contaminated data.
        """
        raise NotImplementedError

    def update_mask(self, rank: int, masked: bool = True) -> None:
        """Set the mask for a specific EP rank. Used during scale-down."""
        raise NotImplementedError

    def set_num_sms(self, num_sms: int):
        pass

    def max_sms_used(self) -> int | None:
        return None  # None means it could use the whole GPU

    def checkpoint_prepare(self) -> None:
        logger.warning_once(
            "%s.checkpoint_prepare is not implemented; skipping.",
            type(self).__name__,
        )

    def checkpoint_restore(self) -> None:
        logger.warning_once(
            "%s.checkpoint_restore is not implemented; skipping.",
            type(self).__name__,
        )

    def combine(self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False):
        raise NotImplementedError

    def allocate_combine_input(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        is_sequence_parallel: bool = False,
    ) -> torch.Tensor | None:
        return None

    def combine_into_output(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
        is_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        output.copy_(self.combine(hidden_states, is_sequence_parallel))
        return output

    def destroy(self):
        pass

    def stage_ep_size(self) -> None:
        pass

    def commit_ep_size(self) -> None:
        pass

    @contextmanager
    def mask_remote_ranks(self) -> Generator[None]:
        yield


class DeviceCommunicatorBase:
    """Base class for device-specific communicator.
    It can use the `cpu_group` to initialize the communicator.
    If the device has PyTorch integration (PyTorch can recognize its
    communication backend), the `device_group` will also be given.
    """

    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
        global_ranks: list[int] | None = None,
        global_world_size: int | None = None,
        use_all2all: bool = False,
    ):
        self.device = device or torch.device("cpu")
        self.cpu_group = cpu_group
        self.device_group = device_group
        self.unique_name = unique_name

        # Check if this is a stateless process group
        from torch.distributed.distributed_c10d import _world

        is_stateless = _world.pg_map.get(cpu_group, None) is None

        if is_stateless:
            # For stateless groups, we can't use torch.distributed methods
            self.rank = cpu_group.rank()
            self.world_size = cpu_group.size()
            assert global_ranks is not None
            assert global_world_size is not None
            self.ranks = global_ranks
            self.global_rank = self.ranks[self.rank]
            self.global_world_size = global_world_size
            self.rank_in_group = self.rank
        else:
            self.rank = dist.get_rank(cpu_group)
            self.world_size = dist.get_world_size(cpu_group)
            self.ranks = dist.get_process_group_ranks(cpu_group)
            self.global_rank = dist.get_rank()
            self.global_world_size = dist.get_world_size()
            self.rank_in_group = dist.get_group_rank(self.cpu_group, self.global_rank)

        all2all_backend = None
        from vllm.config import get_current_vllm_config_or_none

        config = get_current_vllm_config_or_none()
        if config is not None:
            all2all_backend = config.parallel_config.all2all_backend

        self.is_ep_communicator = unique_name.split(":")[0] == "ep"
        self.use_all2all = self.is_ep_communicator and use_all2all
        self.all2all_backend = all2all_backend
        self.all2all_manager: All2AllManagerBase | None = None

    @property
    def supports_sharded_sequential_sampling(self) -> bool:
        """Whether TP can exchange vocab shards and gather sequential drafts."""
        return False

    def retire_device_collectives(self) -> "DeviceCommunicatorBase":
        """Retire stale device collectives after fault-tolerant scale-down."""
        return FTOnlyCommunicator(self)

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        dist.all_reduce(input_, group=self.device_group)
        return input_

    def checkpoint_prepare(self) -> None:
        """Prepare reclaimable communicator state for checkpoint (default: no-op)."""

    def checkpoint_restore(self) -> None:
        """Restore communicator state after checkpoint (default: no-op)."""

    def _suspend_workspaces(self) -> None:
        """Release reclaimable auxiliary workspaces for sleep (default: no-op)."""

    def _resume_workspaces(self) -> None:
        """Restore auxiliary workspaces released by `_suspend_workspaces`."""

    def _suspend_comm(self) -> None:
        """Release reclaimable communicator memory without workspaces."""

    def _resume_comm(self) -> None:
        """Restore communicator memory released by `_suspend_comm`."""

    def suspend(self) -> None:
        """Release reclaimable communicator memory (default: no-op).

        Subclasses that split auxiliary workspace and communicator teardown
        (or subclass `CudaCommunicator`) should override `_suspend_workspaces`
        and `_suspend_comm` so `parallel_state` can run two-pass global LIFO
        teardown across parallel groups.
        """
        self._suspend_workspaces()
        self._suspend_comm()

    def resume(self) -> None:
        """Restore memory released by `suspend` (default: no-op).

        Subclasses using the two-pass split hooks should override
        `_resume_comm` and `_resume_workspaces`.
        """
        self._resume_comm()
        self._resume_workspaces()

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()
        input_size = input_.size()
        # NOTE: we have to use concat-style all-gather here,
        # stack-style all-gather has compatibility issues with
        # torch.compile . see https://github.com/pytorch/pytorch/issues/138795
        output_size = (input_size[0] * self.world_size,) + input_size[1:]
        # Allocate output tensor.
        output_tensor = torch.empty(
            output_size, dtype=input_.dtype, device=input_.device
        )
        # All-gather.
        dist.all_gather_into_tensor(output_tensor, input_, group=self.device_group)
        # Reshape
        output_tensor = output_tensor.reshape((self.world_size,) + input_size)
        output_tensor = output_tensor.movedim(0, dim)
        output_tensor = output_tensor.reshape(
            input_size[:dim]
            + (self.world_size * input_size[dim],)
            + input_size[dim + 1 :]
        )
        return output_tensor

    def all_gatherv(
        self,
        input_: torch.Tensor | list[torch.Tensor],
        dim: int = 0,
        sizes: list[int] | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        raise NotImplementedError

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        world_size = self.world_size
        # Bypass the function if we are using only 1 GPU.
        if world_size == 1:
            return input_
        assert -input_.dim() <= dim < input_.dim(), (
            f"Invalid dim ({dim}) for input tensor with shape {input_.size()}"
        )

        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        # Note: This will produce an incorrect answer if we don't make
        # the input_tensor contiguous. Possible bug in reduce_scatter_tensor?
        input_tensor = input_.movedim(0, dim).contiguous()

        assert input_tensor.shape[0] % world_size == 0
        chunk_size = input_tensor.shape[0] // world_size
        output_shape = (chunk_size,) + input_tensor.shape[1:]

        output_tensor = torch.empty(
            output_shape, dtype=input_tensor.dtype, device=input_tensor.device
        )

        # Perform reduce-scatter operation
        torch.distributed.reduce_scatter_tensor(
            output_tensor, input_tensor, group=self.device_group
        )

        # Reshape before returning
        return output_tensor.movedim(0, dim).contiguous()

    def reduce_scatterv(
        self, input_: torch.Tensor, dim: int = -1, sizes: list[int] | None = None
    ) -> torch.Tensor:
        raise NotImplementedError

    def reduce_scatterv_into_output(
        self,
        input_: torch.Tensor,
        output: torch.Tensor,
        dim: int = -1,
        sizes: list[int] | None = None,
    ) -> torch.Tensor:
        output.copy_(self.reduce_scatterv(input_, dim, sizes))
        return output

    def get_symmetric_memory_buffer(
        self,
        role: str,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        return None

    def all_to_all_single(
        self,
        input_: torch.Tensor,
        output_split_sizes: list[int] | None = None,
        input_split_sizes: list[int] | None = None,
    ) -> torch.Tensor:
        """All-to-all over dim 0, split evenly across ranks if sizes are None."""
        if self.world_size == 1:
            return input_
        input_ = input_.contiguous()
        if output_split_sizes is None:
            output = torch.empty_like(input_)
        else:
            output = torch.empty(
                (sum(output_split_sizes), *tuple(input_.shape[1:])),
                dtype=input_.dtype,
                device=input_.device,
            )
        torch.distributed.all_to_all_single(
            output,
            input_,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=self.device_group,
        )
        return output

    def gather(
        self, input_: torch.Tensor, dst: int = 0, dim: int = -1
    ) -> torch.Tensor | None:
        """NOTE: We assume that the input tensor is on the same device across
        all the ranks.
        NOTE: `dst` is the local rank of the destination rank.
        """
        world_size = self.world_size
        assert -input_.dim() <= dim < input_.dim(), (
            f"Invalid dim ({dim}) for input tensor with shape {input_.size()}"
        )
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        # Allocate output tensor.
        if self.rank_in_group == dst:
            gather_list = [torch.empty_like(input_) for _ in range(world_size)]
        else:
            gather_list = None
        # Gather.
        torch.distributed.gather(
            input_, gather_list, dst=self.ranks[dst], group=self.device_group
        )
        if self.rank_in_group == dst:
            output_tensor = torch.cat(gather_list, dim=dim)
        else:
            output_tensor = None
        return output_tensor

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        """Sends a tensor to the destination rank in a blocking way."""
        """NOTE: `dst` is the local rank of the destination rank."""
        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size
        torch.distributed.send(tensor, self.ranks[dst], self.device_group)

    def recv(
        self, size: torch.Size, dtype: torch.dtype, src: int | None = None
    ) -> torch.Tensor:
        """Receives a tensor from the source rank."""
        """NOTE: `src` is the local rank of the source rank."""
        if src is None:
            src = (self.rank_in_group - 1) % self.world_size

        tensor = torch.empty(size, dtype=dtype, device=self.device)
        torch.distributed.recv(tensor, self.ranks[src], self.device_group)
        return tensor

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Broadcast a tensor from source rank to all ranks."""
        if self.world_size == 1:
            return tensor
        torch.distributed.broadcast(tensor, self.ranks[src], self.device_group)
        return tensor

    def destroy(self):
        pass

    def dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """Dispatch the hidden states and router logits to the appropriate device.
        This is a no-op in the base class.
        """
        if extra_tensors is not None:
            return hidden_states, router_logits, extra_tensors
        return hidden_states, router_logits

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """Dispatch the hidden states and topk weights/ids to the appropriate device.
        This is a no-op in the base class.
        """
        if extra_tensors is not None:
            return hidden_states, topk_weights, topk_ids, extra_tensors
        return hidden_states, topk_weights, topk_ids

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        """Combine the hidden states and router logits from the appropriate device.
        This is a no-op in the base class.
        """
        return hidden_states

    def allocate_combine_input(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        is_sequence_parallel: bool = False,
    ) -> torch.Tensor | None:
        return None

    def combine_into_output(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
        is_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        output.copy_(self.combine(hidden_states, is_sequence_parallel))
        return output

    def batch_isend_irecv(self, p2p_ops: list):
        raise NotImplementedError


class FTOnlyCommunicator(DeviceCommunicatorBase):
    """Retired device communicator retaining only fault-tolerant all2all."""

    _ALL2ALL_METHODS = frozenset(
        {
            "dispatch_router_logits",
            "dispatch",
            "combine",
            "allocate_combine_input",
            "combine_into_output",
        }
    )

    # Preserve checkpoint and sleep hooks after fault scale-down. The lifecycle
    # walker still visits these groups, which no longer own NCCL resources.
    _ALLOWED_METHODS = frozenset(
        {
            "checkpoint_prepare",
            "checkpoint_restore",
            "_suspend_workspaces",
            "_resume_workspaces",
            "_suspend_comm",
            "_resume_comm",
            "suspend",
            "resume",
            "retire_device_collectives",
            "destroy",
        }
    )

    def __init__(self, original: DeviceCommunicatorBase):
        self.unique_name = original.unique_name
        self.all2all_manager = original.all2all_manager
        if self.all2all_manager is not None and not (
            self.all2all_manager.support_fault_tolerance
        ):
            raise ValueError("Retirement requires fault-tolerant all2all")
        original.all2all_manager = None

    def __getattribute__(self, name: str) -> Any:
        if name in FTOnlyCommunicator._ALL2ALL_METHODS:
            assert self.all2all_manager is not None
            return getattr(self.all2all_manager, name)
        value = super().__getattribute__(name)
        if (
            callable(value)
            and name not in FTOnlyCommunicator._ALLOWED_METHODS
            and not (name.startswith("__") and name.endswith("__"))
        ):
            raise RuntimeError(
                f"Device collectives for {self.unique_name!r} are retired; "
                f"{name!r} is unavailable"
            )
        return value

    def retire_device_collectives(self) -> "FTOnlyCommunicator":
        return self

    def destroy(self):
        if self.all2all_manager is not None:
            self.all2all_manager.destroy()
            self.all2all_manager = None
