# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NCCL-EP Groups and shared routing Handles for PyTorch tensors."""

from __future__ import annotations

import ctypes
import os
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm.distributed.utils import all_reduce_int
from vllm.logger import init_logger

if TYPE_CHECKING:
    from nccl.core import Communicator  # type: ignore[import-not-found]
    from nccl.ep import Group as NativeGroup  # type: ignore[import-not-found]
    from nccl.ep import Handle as NativeHandle  # type: ignore[import-not-found]

    from vllm.config.nccl_ep import Algorithm, Layout, NcclEPGroupConfig
    from vllm.distributed.utils import StatelessProcessGroup

    from .pynccl import PyNcclCommunicator

logger = init_logger(__name__)

_GroupKey = tuple[str, str, int, int, int, int]
_HandleKey = tuple[_GroupKey, int, int]


@dataclass(frozen=True)
class NcclEPGroup:
    """A shared native Group and the layout and capacities it serves."""

    native_group: NativeGroup
    algorithm: Algorithm
    layout: Layout
    max_tokens_per_rank: int
    recv_capacity: int

    @property
    def combine_applies_router_weights(self) -> bool:
        return self.algorithm == "ll" and self.layout == "expert_major"

    def init_handle(self, num_topk: int) -> NcclEPHandle:
        """Create a routing Handle for this Group's receive layout."""
        from nccl import ep as nccl_ep  # type: ignore[import-not-found]

        layout = getattr(nccl_ep.Layout, self.layout.upper())
        config = (
            nccl_ep.HandleConfig(dispatch_output_per_expert_alignment=1)
            if (self.algorithm, self.layout) == ("ht", "expert_major")
            else None
        )
        handle = self.native_group.init_handle(layout, config=config, num_topk=num_topk)
        return NcclEPHandle(self, handle)


@dataclass(frozen=True)
class NcclEPHandles:
    prefill: tuple[NcclEPHandle, ...]
    decode: tuple[NcclEPHandle, ...] = ()


class NcclEPHandle:
    """Bind routes and launch dispatch and combine on one native Handle."""

    def __init__(self, group: NcclEPGroup, handle: NativeHandle) -> None:
        self.group = group
        self._handle = handle
        self._device: torch.device | None = None
        self._routing: torch.Tensor | None = None  # unref: ignore[unused-attribute]
        # Keep the LL dispatch or combine descriptors alive until complete()
        # launches the receive phase.
        self._pending_descriptors: tuple[  # unref: ignore[unused-attribute]
            object, ...
        ] = ()
        self._pending_stream: torch.cuda.Stream | None = None
        self._done: torch.cuda.Event | None = None
        self._done_stream: torch.cuda.Stream | None = None
        self._in_flight = False

    @property
    def device(self) -> torch.device | None:
        return self._device

    @property
    def in_flight(self) -> bool:
        return self._in_flight

    def dispatch(
        self,
        routing: torch.Tensor,
        tokens: torch.Tensor,
        *,
        topk_weights: torch.Tensor,
        scales: torch.Tensor | None,
        recv_tokens: torch.Tensor,
        recv_weights: torch.Tensor | None,
        recv_ids: torch.Tensor | None,
        recv_scales: torch.Tensor | None,
        recv_counts: torch.Tensor | None,
        recv_offsets: torch.Tensor | None,
        recv_total: torch.Tensor | None,
        use_native_fp8: bool,
        round_scales: bool,
        staged: bool,
        stream: torch.cuda.Stream,
        capturing: bool = False,
    ) -> None:
        from nccl import ep as nccl_ep  # type: ignore[import-not-found]

        if self._in_flight:
            raise RuntimeError("NCCL EP dispatch has an unfinished invocation.")
        if not capturing and self._done is not None and stream != self._done_stream:
            stream.wait_event(self._done)

        tensor = nccl_ep.Tensor
        combine_applies_router_weights = self.group.combine_applies_router_weights
        inputs = nccl_ep.DispatchInputs(
            tokens=tensor(tokens),
            topk_weights=None
            if combine_applies_router_weights
            else tensor(topk_weights),
            scales=tensor(scales) if scales is not None else None,
        )
        outputs = nccl_ep.DispatchOutputs(
            tokens=tensor(recv_tokens),
            topk_weights=tensor(recv_weights) if recv_weights is not None else None,
            topk_idx=tensor(recv_ids) if recv_ids is not None else None,
            scales=tensor(recv_scales) if recv_scales is not None else None,
        )
        expert_counts = tensor(recv_counts) if recv_counts is not None else None
        handle_layout = None
        if self.group.algorithm == "ht":
            assert recv_total is not None
            handle_layout = nccl_ep.LayoutInfo(
                expert_counters=expert_counts,
                expert_offsets=tensor(recv_offsets)
                if recv_offsets is not None
                else None,
                recv_total_counter=tensor(recv_total),
            )
        dispatch_layout = nccl_ep.LayoutInfo(
            expert_counters=expert_counts if combine_applies_router_weights else None,
            recv_topk_idx_kind=nccl_ep.ExpertIdKind.GLOBAL,
        )

        if use_native_fp8:
            recipe = nccl_ep.DispatchQuantizationRecipe.DS_FP8E3M4
        elif scales is not None:
            recipe = nccl_ep.DispatchQuantizationRecipe.FWD
        else:
            recipe = nccl_ep.DispatchQuantizationRecipe.NONE
        self._device = tokens.device
        self._handle.update(
            tensor(routing), layout_info=handle_layout, stream=stream.cuda_stream
        )
        # The Handle keeps the routing tensor's address until the following update.
        self._routing = routing
        self._handle.dispatch(
            inputs,
            outputs,
            layout_info=dispatch_layout,
            config=nccl_ep.DispatchConfig(
                send_only=int(staged),
                quantization_recipe=recipe,
                round_scales=int(round_scales),
            ),
            stream=stream.cuda_stream,
        )
        self._in_flight = True
        if staged:
            self._pending_descriptors = (inputs, outputs, dispatch_layout)
            self._pending_stream = stream

    def combine(
        self,
        expert_output: torch.Tensor,
        output: torch.Tensor,
        *,
        weights: torch.Tensor | None,
        staged: bool,
        stream: torch.cuda.Stream,
    ) -> None:
        from nccl import ep as nccl_ep  # type: ignore[import-not-found]

        inputs = nccl_ep.CombineInputs(tokens=nccl_ep.Tensor(expert_output))
        outputs = nccl_ep.CombineOutputs(
            tokens=nccl_ep.Tensor(output),
            topk_weights=nccl_ep.Tensor(weights) if weights is not None else None,
        )
        self._handle.combine(
            inputs,
            outputs,
            config=nccl_ep.CombineConfig(send_only=int(staged)),
            stream=stream.cuda_stream,
        )
        if staged:
            self._pending_descriptors = (inputs, outputs)
            self._pending_stream = stream

    def complete(self) -> None:
        if self._pending_stream is not None:
            self._handle.complete(stream=self._pending_stream.cuda_stream)
            self._pending_stream = None
            self._pending_descriptors = ()

    def complete_combine(
        self,
        stream: torch.cuda.Stream,
        *,
        capturing: bool,
        done_event: torch.cuda.Event | None = None,
    ) -> None:
        self.complete()
        if not capturing:
            if done_event is not None:
                self._done = done_event
            else:
                if self._done is None:
                    self._done = torch.cuda.Event()
                self._done.record(stream)
            self._done_stream = stream
        self._in_flight = False

    def destroy(self) -> None:
        self._handle.destroy()
        self._routing = None
        self._device = None
        self._done = None
        self._done_stream = None
        self._in_flight = False


class NcclEPGroupCache:
    """Own the native Groups and routing Handles for one EP process group."""

    def __init__(
        self,
        cpu_group: dist.ProcessGroup,
        tcp_store_group: StatelessProcessGroup | None,
        *,
        pynccl_comm: PyNcclCommunicator | None,
    ) -> None:
        self._cpu_group = cpu_group
        self._tcp_store_group = tcp_store_group
        self._world_size = cpu_group.size()
        self._pynccl_comm = pynccl_comm
        self._comm: Communicator | None = None
        self._owns_comm = True
        self._groups: dict[_GroupKey, NcclEPGroup] = {}
        self._handles: dict[_HandleKey, NcclEPHandle] = {}

    def _get_pynccl_comm_ptr(self) -> int | None:
        from nccl import core as nccl_core  # type: ignore[import-not-found]

        pynccl_comm = self._pynccl_comm
        if pynccl_comm is None or pynccl_comm.disabled:
            return None
        libnccl = nccl_core.get_version().libnccl
        if libnccl is None or libnccl.path is None:
            return None
        try:
            lib = ctypes.CDLL(libnccl.path, mode=os.RTLD_NOLOAD)
        except OSError:
            return None
        if lib._handle != pynccl_comm.nccl.lib._handle:
            return None
        return pynccl_comm.comm.value

    def _init_communicator(self) -> Communicator:
        from nccl import core as nccl_core  # type: ignore[import-not-found]

        ptr = self._get_pynccl_comm_ptr()
        # Every rank must use the same communicator for collective group creation.
        if self._tcp_store_group is not None:
            borrow = all(self._tcp_store_group.all_gather_obj(ptr is not None))
        else:
            borrow = bool(all_reduce_int(self._cpu_group, int(ptr is not None)))
        if borrow:
            assert ptr is not None
            comm = nccl_core.Communicator(ptr=ptr)
            self._owns_comm = False
            logger.debug("NCCL-EP is reusing the EP group's PyNccl communicator.")
            return comm

        rank = self._cpu_group.rank()
        unique_id = nccl_core.get_unique_id() if rank == 0 else None
        if self._tcp_store_group is not None:
            unique_id = self._tcp_store_group.broadcast_obj(unique_id, src=0)
        else:
            values = [unique_id]
            dist.broadcast_object_list(values, group=self._cpu_group, group_src=0)
            unique_id = values[0]
        if unique_id is None:
            raise RuntimeError("NCCL-EP bootstrap did not receive a unique ID.")
        return nccl_core.Communicator.init(
            nranks=self._world_size, rank=rank, unique_id=unique_id
        )

    def _get_or_create_group(
        self,
        config: NcclEPGroupConfig,
        num_experts: int,
        num_topk: int,
        token_bytes: int,
    ) -> tuple[_GroupKey, NcclEPGroup]:
        """Look up one phase Group while the manager lock is held."""
        from nccl import ep as nccl_ep  # type: ignore[import-not-found]

        algorithm, layout = config.algorithm, config.layout
        max_tokens_per_rank = config.max_tokens_per_rank
        assert algorithm is not None and layout is not None
        assert isinstance(max_tokens_per_rank, int)
        if max_tokens_per_rank <= 0:
            raise ValueError("NCCL-EP requires a positive dispatch token capacity.")

        recv_capacity = self._world_size * max_tokens_per_rank
        if (algorithm, layout) == ("ht", "expert_major"):
            # HT/EM uses one receive row per local expert hit by a token.
            recv_capacity *= min(num_topk, num_experts // self._world_size)

        key = (
            algorithm,
            layout,
            num_experts,
            max_tokens_per_rank,
            recv_capacity,
            token_bytes,
        )
        if key not in self._groups:
            if self._comm is None:
                self._comm = self._init_communicator()
            native_config = nccl_ep.GroupConfig(
                algorithm=(
                    nccl_ep.Algorithm.HIGH_THROUGHPUT
                    if algorithm == "ht"
                    else nccl_ep.Algorithm.LOW_LATENCY
                ),
                num_experts=num_experts,
                max_dispatch_tokens_per_rank=max_tokens_per_rank,
                max_recv_tokens_per_rank=recv_capacity if algorithm == "ht" else 0,
                max_token_bytes=token_bytes,
            )
            self._groups[key] = NcclEPGroup(
                native_group=nccl_ep.Group.create(self._comm, native_config),
                algorithm=algorithm,
                layout=layout,
                max_tokens_per_rank=max_tokens_per_rank,
                recv_capacity=recv_capacity,
            )
        return key, self._groups[key]

    def get_or_create(
        self,
        *,
        prefill: NcclEPGroupConfig,
        decode: NcclEPGroupConfig | None,
        num_experts: int,
        num_topk: int,
        token_bytes: int,
        num_ubatches: int = 1,
    ) -> NcclEPHandles:
        """Look up shared phase Groups and Handles in collective order."""
        if num_experts <= 0 or num_experts % self._world_size:
            raise ValueError(
                f"NCCL-EP requires a positive number of experts split evenly over "
                f"{self._world_size} EP ranks, got {num_experts}."
            )
        if num_topk <= 0:
            raise ValueError("NCCL-EP requires a positive top-k count.")
        if token_bytes <= 0 or token_bytes % 16:
            raise ValueError("NCCL-EP requires token bytes to be a multiple of 16.")
        if num_ubatches <= 0:
            raise ValueError("NCCL-EP requires a positive microbatch count.")
        if decode is not None:
            prefill_cap = prefill.max_tokens_per_rank
            decode_cap = decode.max_tokens_per_rank
            assert isinstance(prefill_cap, int) and isinstance(decode_cap, int)
            if not (0 < decode_cap < prefill_cap):
                raise ValueError(
                    "NCCL-EP decode Group requires a positive per-rank capacity "
                    "smaller than the prefill capacity."
                )

        prefill_entry = self._get_or_create_group(
            prefill, num_experts, num_topk, token_bytes
        )
        decode_entry = (
            self._get_or_create_group(decode, num_experts, num_topk, token_bytes)
            if decode is not None
            else None
        )

        # Handle creation may grow group buffers referenced by CUDA graphs.
        # Reuse handles per (Group, num_topk, ubatch) across layers and reloads.
        created: dict[_HandleKey, NcclEPHandle] = {}
        with ExitStack() as cleanup:

            def get_phase_handles(
                group_key: _GroupKey, group: NcclEPGroup
            ) -> tuple[NcclEPHandle, ...]:
                handles = []
                for ubatch_id in range(num_ubatches):
                    handle_key = (group_key, num_topk, ubatch_id)
                    handle = self._handles.get(handle_key) or created.get(handle_key)
                    if handle is None:
                        handle = group.init_handle(num_topk)
                        cleanup.callback(handle.destroy)
                        created[handle_key] = handle
                    handles.append(handle)
                return tuple(handles)

            prefill_handles = get_phase_handles(*prefill_entry)
            decode_handles = (
                get_phase_handles(*decode_entry) if decode_entry is not None else ()
            )
            self._handles.update(created)
            cleanup.pop_all()

        return NcclEPHandles(prefill=prefill_handles, decode=decode_handles)

    def max_sms_used(self) -> int | None:
        # LL runs DBO on the compute stream; HT overlaps on the comm stream.
        if self._groups and all(
            group.algorithm == "ll" for group in self._groups.values()
        ):
            return 0
        return None

    def destroy(self) -> None:
        handles = tuple(self._handles.values())
        for handle in reversed(handles):
            handle.complete()
        devices = {handle.device for handle in handles if handle.device is not None}
        for device in devices:
            # Graph replay can enqueue work without entering the adapter.
            torch.accelerator.synchronize(device)
        for handle in reversed(handles):
            handle.destroy()
        self._handles.clear()
        for group in reversed(self._groups.values()):
            group.native_group.destroy()
        self._groups.clear()
        if self._comm is not None and self._owns_comm:
            self._comm.destroy()
        self._comm = None
