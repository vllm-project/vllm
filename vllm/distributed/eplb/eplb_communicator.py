# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EPLB communicator implementations and factory."""

import contextlib
import itertools
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import timedelta

import numpy as np
import torch
from torch.distributed import (
    P2POp,
    ProcessGroup,
    batch_isend_irecv,
)

import vllm.distributed.nixl_utils as nixl_utils
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.device_communicators.pynccl_wrapper import (
    ncclDataTypeEnum,
)
from vllm.distributed.eplb.eplb_utils import device_stream
from vllm.distributed.parallel_state import (
    GroupCoordinator,
    get_pp_group,
    in_the_same_node_as,
    is_local_first_rank,
)
from vllm.distributed.stateless_coordinator import StatelessGroupCoordinator
from vllm.distributed.utils import is_weak_contiguous
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import PIN_MEMORY, async_tensor_h2d

logger = init_logger(__name__)


def has_nixl() -> bool:
    """Whether the optional NIXL package is available."""
    return nixl_utils.NixlWrapper is not None


class EplbCommunicator(ABC):
    """Abstract EPLB communicator for expert weight transfers."""

    @abstractmethod
    def add_send(
        self,
        tensors: list[torch.Tensor],
        dst_rank: int,
        expert_id: int,
    ) -> None:
        pass

    @abstractmethod
    def add_recv(
        self,
        tensors: list[torch.Tensor],
        src_rank: int,
        expert_id: int,
    ) -> None:
        pass

    @abstractmethod
    def execute(self) -> None:
        """Complete all enqueued transfers.

        Some backends perform communication here; others (e.g. NIXL)
        issue transfers eagerly in add_recv and only wait here.
        On return, all data is available in the destination buffers.
        """

    def set_transfer_context(  # noqa: B027
        self,
        old_indices: np.ndarray,
        layer_idx: int,
        recv_rows: Sequence[dict[int, int]] | None = None,
    ) -> None:
        """Pre-set layer context before add_send/add_recv calls.

        Default is a no-op; overridden by backends (e.g. NIXL) that need
        layer-level context to issue transfers inside add_recv.

        Args:
            old_indices: Global physical-to-logical map before the move.
            layer_idx: Index of the MoE layer being transferred.
            recv_rows: Per EP rank, the `expert_buffer` row each expert
                received by that rank lands in. Only push backends need it.

        """

    @property
    def needs_recv_rows(self) -> bool:
        """Whether set_transfer_context must be given every rank's recv rows."""
        return False

    @property
    def owned_expert_buffer(self) -> list[torch.Tensor] | None:
        """Backend-allocated receive buffer, or `None` to use the caller's."""
        return None

    @property
    def needs_profile_buffer_reservation(self) -> bool:
        """Whether the profile path must run a dummy collective operation to reserve
        communication buffers."""
        return True

    def set_stream(self, stream: torch.Stream | None) -> None:
        self._stream = stream

    def _log_initialized(self) -> None:
        if is_local_first_rank():
            logger.info("Initialized EPLB communicator: %s.", self.__class__.__name__)


class TorchDistNcclEplbCommunicator(EplbCommunicator):
    """EPLB communicator backed by torch.distributed isend/irecv."""

    def __init__(
        self,
        ep_group: ProcessGroup,
        stream: torch.Stream | None = None,
    ) -> None:
        self._ep_group = ep_group
        self._stream = stream
        self._p2p_ops: list[P2POp] = []
        self._log_initialized()

    def add_send(
        self,
        tensors: list[torch.Tensor],
        dst_rank: int,
        expert_id: int,  # unused by this backend
    ) -> None:
        for tensor in tensors:
            self._p2p_ops.append(
                P2POp(
                    torch.distributed.isend,
                    tensor,
                    group=self._ep_group,
                    group_peer=dst_rank,
                )
            )

    def add_recv(
        self,
        tensors: list[torch.Tensor],
        src_rank: int,
        expert_id: int,  # unused by this backend
    ) -> None:
        for tensor in tensors:
            self._p2p_ops.append(
                P2POp(
                    torch.distributed.irecv,
                    tensor,
                    group=self._ep_group,
                    group_peer=src_rank,
                )
            )

    def execute(self) -> None:
        if not self._p2p_ops:
            return
        try:
            with device_stream(self._stream):
                reqs = batch_isend_irecv(self._p2p_ops)
                for req in reqs:
                    req.wait()
        finally:
            self._p2p_ops.clear()


class TorchDistGlooStagedEplbCommunicator(EplbCommunicator):
    """EPLB communicator using gloo P2P with CPU staging."""

    def __init__(
        self,
        cpu_group: ProcessGroup,
        stream: torch.Stream | None = None,
    ) -> None:
        self._cpu_group = cpu_group
        self._stream = stream
        self._ops: list[tuple[str, torch.Tensor, int]] = []
        self._log_initialized()

    def add_send(
        self,
        tensors: list[torch.Tensor],
        dst_rank: int,
        expert_id: int,  # unused by this backend
    ) -> None:
        for tensor in tensors:
            self._ops.append(("send", tensor, dst_rank))

    def add_recv(
        self,
        tensors: list[torch.Tensor],
        src_rank: int,
        expert_id: int,  # unused by this backend
    ) -> None:
        for tensor in tensors:
            self._ops.append(("recv", tensor, src_rank))

    def execute(self) -> None:
        if not self._ops:
            return

        p2p_ops: list[P2POp] = []
        recv_staging: list[tuple[torch.Tensor, torch.Tensor]] = []

        def build_ops() -> None:
            for op, tensor, peer_rank in self._ops:
                if op == "send":
                    cpu_tensor = tensor.to(device="cpu", non_blocking=True)
                    p2p_ops.append(
                        P2POp(
                            torch.distributed.isend,
                            cpu_tensor,
                            group=self._cpu_group,
                            group_peer=peer_rank,
                        )
                    )
                    continue
                cpu_tensor = torch.empty_like(
                    tensor, device="cpu", pin_memory=PIN_MEMORY
                )
                p2p_ops.append(
                    P2POp(
                        torch.distributed.irecv,
                        cpu_tensor,
                        group=self._cpu_group,
                        group_peer=peer_rank,
                    )
                )
                recv_staging.append((tensor, cpu_tensor))

        try:
            with device_stream(self._stream):
                build_ops()
        finally:
            self._ops.clear()

        # Wait for all D2H copies to finish
        # before issuing gloo batch_isend_irecv operations.
        with gpu_sync_allowed():
            if self._stream is not None:
                self._stream.synchronize()
            else:
                torch.accelerator.current_stream().synchronize()

        reqs = batch_isend_irecv(p2p_ops)
        for req in reqs:
            req.wait()

        if not recv_staging:
            return
        with device_stream(self._stream):
            for dst_tensor, cpu_tensor in recv_staging:
                dst_tensor.copy_(cpu_tensor, non_blocking=True)


class TorchDistXCCLStagedEplbCommunicator(EplbCommunicator):
    """EPLB communicator using XCCL device-to-device P2P on XPU."""

    def __init__(
        self,
        ep_group: ProcessGroup,
        stream: torch.Stream | None = None,
    ) -> None:
        self._ep_group = ep_group
        self._stream = stream
        self._ops: list[tuple[str, torch.Tensor, int]] = []
        self._log_initialized()

    def add_send(
        self,
        tensors: list[torch.Tensor],
        dst_rank: int,
        expert_id: int,  # unused by this backend
    ) -> None:
        for tensor in tensors:
            self._ops.append(("send", tensor, dst_rank))

    def add_recv(
        self,
        tensors: list[torch.Tensor],
        src_rank: int,
        expert_id: int,  # unused by this backend
    ) -> None:
        for tensor in tensors:
            self._ops.append(("recv", tensor, src_rank))

    def execute(self) -> None:
        if not self._ops:
            return

        p2p_ops: list[P2POp] = []
        try:
            for op, tensor, peer_rank in self._ops:
                send_or_recv = (
                    torch.distributed.isend if op == "send" else torch.distributed.irecv
                )
                p2p_ops.append(
                    P2POp(
                        send_or_recv,
                        tensor,
                        peer_rank,
                        self._ep_group,
                    )
                )
        finally:
            self._ops.clear()

        with device_stream(self._stream):
            reqs = batch_isend_irecv(p2p_ops)
            for req in reqs:
                req.wait()


class NixlEplbCommunicator(EplbCommunicator):
    """EPLB communicator backed by NIXL READ transfers."""

    def __init__(
        self,
        cpu_group: ProcessGroup,
        all_expert_weights: Sequence[Sequence[torch.Tensor]],
        expert_buffer: Sequence[torch.Tensor],
    ) -> None:
        """Create a NIXL-backed EPLB communicator.

        Args:
            cpu_group: CPU process group for metadata exchange.
            all_expert_weights: Expert weight tensors for all MoE layers.
            expert_buffer: Pre-allocated receive buffer tensors.

        """
        assert all_expert_weights, (
            "NixlEplbCommunicator requires non-empty all_expert_weights."
        )
        assert expert_buffer, "NixlEplbCommunicator requires non-empty expert_buffer."
        nixl_wrapper_cls = nixl_utils.NixlWrapper
        if nixl_wrapper_cls is None:
            raise RuntimeError("NIXL is unavailable.")

        self._cpu_group = cpu_group
        self._world_size = cpu_group.size()
        self._rank = cpu_group.rank()

        self._all_expert_weights = all_expert_weights
        self._expert_buffer = expert_buffer
        self._num_local_experts: int = all_expert_weights[0][0].shape[0]
        self._device = all_expert_weights[0][0].device

        for layer_tensors in all_expert_weights:
            for tensor in layer_tensors:
                assert is_weak_contiguous(tensor), (
                    "Expert weight tensors must be contiguous in memory"
                )
                assert tensor.device == self._device, (
                    "All local EPLB tensors are expected to be on the same "
                    f"device: expected={self._device}, got={tensor.device}"
                )
        for tensor in expert_buffer:
            assert is_weak_contiguous(tensor), (
                "expert_buffer tensors must be contiguous in memory"
            )

        # (local_dlist, remote_dlist, xfer_handle) for in-flight READs;
        # accumulated by add_recv, drained by execute.
        self._xfer_entries: list[tuple[int, int, int]] = []
        # Per-rank expert_id -> physical row; set by set_transfer_context.
        self._expert_to_src_row: list[dict[int, int]] | None = None
        self._layer_idx: int | None = None
        self.set_stream(None)

        nixl_agent_config = nixl_utils.nixl_agent_config
        config = (
            nixl_agent_config(capture_telemetry=False)
            if nixl_agent_config is not None
            else None
        )
        self._nixl_wrapper = nixl_wrapper_cls(self._make_agent_name(), config)
        self._nixl_memory_type = "VRAM"
        # NIXL registration handles; deregistered in __del__.
        self._registered_descs: list[object] = []
        self._remote_agents: dict[int, str] = {}
        # peer -> (layer, tensor) -> (base_ptr, bytes_per_expert, dev_id).
        self._remote_send_meta: dict[
            int, dict[tuple[int, int], tuple[int, int, int]]
        ] = {}

        self._cuda_device_id = int(self._device.index or 0)
        self._init_step("buffers", self._init_registered_buffers)
        self._init_remote_state()
        self._log_initialized()

    def _init_remote_state(self) -> None:
        """Exchange NIXL agent metadata and RDMA pointer info with all peers.

        This is a collective operation (uses `all_gather_object` twice).
        """
        self._init_step("agents", self._init_remote_agents)
        self._init_step("send meta", self._exchange_remote_send_meta)

    @property
    def needs_profile_buffer_reservation(self) -> bool:
        return False

    @staticmethod
    def _init_step(name: str, fn: object, *args: object, **kwargs: object) -> None:
        try:
            fn(*args, **kwargs)  # type: ignore[operator]
        except Exception as exc:
            raise RuntimeError(f"NIXL EPLB init failed: {name}") from exc

    def _make_agent_name(self) -> str:
        """Build a deployment-unique nixl agent name."""
        pp_size = get_pp_group().world_size
        pp_suffix = f"-pp{get_pp_group().rank_in_group}" if pp_size > 1 else ""
        uid = uuid.uuid4().hex[:8]
        return f"eplb-{self._rank}{pp_suffix}-{uid}"

    def set_stream(self, stream: torch.Stream | None) -> None:
        self._stream = stream

    def add_send(
        self,
        tensors: list[torch.Tensor],
        dst_rank: int,
        expert_id: int,
    ) -> None:
        # No-op: NIXL READ is receiver-initiated. The sender's expert
        # weights are pre-registered and always readable in-place.
        pass

    def set_transfer_context(
        self,
        old_indices: np.ndarray,
        layer_idx: int,
        recv_rows: Sequence[dict[int, int]] | None = None,
    ) -> None:
        assert not self._xfer_entries, (
            f"set_transfer_context() called with {len(self._xfer_entries)} "
            f"pending transfers from layer {self._layer_idx}; "
            f"execute() was not called after previous add_recv() calls"
        )
        # NIXL READs bypass device streams; wait for pending copies out of
        # the receive buffer before add_recv overwrites it.
        if current_platform.is_rocm():
            with gpu_sync_allowed():
                torch.accelerator.current_stream().synchronize()
                if self._stream is not None:
                    self._stream.synchronize()
        self._layer_idx = layer_idx
        n = self._num_local_experts
        rank_experts = old_indices[: self._world_size * n].reshape(self._world_size, n)
        self._expert_to_src_row = [
            {int(eid): i for i, eid in enumerate(row) if eid != -1}
            for row in rank_experts
        ]

    def add_recv(
        self,
        tensors: list[torch.Tensor],
        src_rank: int,
        expert_id: int,
    ) -> None:
        # Build NIXL descriptors and issue the RDMA READ immediately,
        # overlapping the transfer with the remaining Python loop in
        # move_to_buffer.
        assert self._expert_to_src_row is not None and self._layer_idx is not None, (
            "set_transfer_context() must be called before add_recv()"
        )
        src_row = self._expert_to_src_row[src_rank][expert_id]
        layer_idx = self._layer_idx

        local_descs: list[tuple[int, int, int]] = []
        remote_descs: list[tuple[int, int, int]] = []
        for t_idx, t in enumerate(tensors):
            send_base, send_stride, remote_dev = self._remote_send_meta[src_rank][
                (layer_idx, t_idx)
            ]
            assert t.nbytes == send_stride, (
                f"tensor {t_idx} size {t.nbytes} != remote stride {send_stride}"
            )
            local_descs.append(
                (
                    t.data_ptr(),
                    t.nbytes,
                    self._cuda_device_id,
                )
            )
            remote_descs.append(
                (
                    send_base + src_row * send_stride,
                    send_stride,
                    remote_dev,
                )
            )

        local_h, remote_h, xfer_h = self._create_peer_xfer(
            src_rank, local_descs, remote_descs
        )
        self._nixl_wrapper.transfer(xfer_h)
        self._xfer_entries.append((local_h, remote_h, xfer_h))

    def _init_remote_agents(self) -> None:
        local_metadata = self._nixl_wrapper.get_agent_metadata()
        gathered_metadata: list[bytes | None] = [None] * self._world_size
        torch.distributed.all_gather_object(
            gathered_metadata, local_metadata, group=self._cpu_group
        )
        for peer in range(self._world_size):
            if peer == self._rank:
                continue
            peer_metadata = gathered_metadata[peer]
            assert peer_metadata is not None
            self._remote_agents[peer] = self._nixl_wrapper.add_remote_agent(
                peer_metadata
            )

    def _init_registered_buffers(self) -> None:
        all_tensors: list[torch.Tensor] = []
        for layer_tensors in self._all_expert_weights:
            all_tensors.extend(layer_tensors)
        all_tensors.extend(self._expert_buffer)

        descs = self._nixl_wrapper.get_reg_descs(all_tensors)
        self._nixl_wrapper.register_memory(descs)
        self._registered_descs.append(descs)

    def _exchange_remote_send_meta(self) -> None:
        """Exchange per-layer per-tensor metadata so receivers can compute
        remote RDMA addresses at transfer time."""
        local_meta: dict[tuple[int, int], tuple[int, int, int]] = {}
        for layer_idx, layer_tensors in enumerate(self._all_expert_weights):
            for t_idx, t in enumerate(layer_tensors):
                nbytes_per_expert = t.nbytes // self._num_local_experts
                local_meta[(layer_idx, t_idx)] = (
                    t.data_ptr(),
                    nbytes_per_expert,
                    self._cuda_device_id,
                )

        # Per-rank map: (layer_idx, tensor_idx) -> (base_ptr, bytes_per_expert, dev_id).
        # add_recv uses base_ptr + src_row * bytes_per_expert to compute
        # the remote RDMA address for each expert.
        gathered_meta: list[dict[tuple[int, int], tuple[int, int, int]] | None] = [
            None
        ] * self._world_size
        torch.distributed.all_gather_object(
            gathered_meta, local_meta, group=self._cpu_group
        )

        local_keys = set(local_meta.keys())
        for peer in self._remote_agents:
            peer_meta = gathered_meta[peer]
            assert peer_meta is not None
            peer_keys = set(peer_meta.keys())
            if peer_keys != local_keys:
                raise RuntimeError(
                    f"NIXL EPLB metadata key mismatch with rank {peer}: "
                    f"local={sorted(local_keys)}, peer={sorted(peer_keys)}"
                )
            for key in local_keys:
                _, local_stride, _ = local_meta[key]
                _, peer_stride, _ = peer_meta[key]
                if local_stride != peer_stride:
                    raise RuntimeError(
                        f"NIXL EPLB nbytes_per_expert mismatch for {key} "
                        f"with rank {peer}: "
                        f"local={local_stride}, peer={peer_stride}"
                    )
            self._remote_send_meta[peer] = peer_meta

    def _wait_for_all_transfers(self, handles: list[int]) -> None:
        pending = set(handles)
        while pending:
            completed: list[int] = []
            for handle in pending:
                state = self._nixl_wrapper.check_xfer_state(handle)
                if state == "DONE":
                    completed.append(handle)
                    continue
                if state != "PROC":
                    raise RuntimeError(f"NIXL transfer failed with state={state}")
            for handle in completed:
                pending.remove(handle)
            if pending:
                time.sleep(0.0005)

    def _create_peer_xfer(
        self,
        src: int,
        local_descs: list[tuple[int, int, int]],
        remote_descs: list[tuple[int, int, int]],
    ) -> tuple[int, int, int]:
        """Create a batched xfer for multiple descriptors from one peer.

        Each element in *local_descs* / *remote_descs* is an
        `(address, size, device_id)` tuple.

        Returns `(local_dlist, remote_dlist, xfer_handle)`.
        """
        local_desc = self._nixl_wrapper.get_xfer_descs(
            local_descs, self._nixl_memory_type
        )
        local_handle = self._nixl_wrapper.prep_xfer_dlist(
            "NIXL_INIT_AGENT",
            local_desc,
        )

        remote_desc = self._nixl_wrapper.get_xfer_descs(
            remote_descs, self._nixl_memory_type
        )
        remote_handle = self._nixl_wrapper.prep_xfer_dlist(
            self._remote_agents[src],
            remote_desc,
        )

        indices = np.arange(len(local_descs), dtype=np.int32)
        xfer_handle = self._nixl_wrapper.make_prepped_xfer(
            "READ",
            local_handle,
            indices,
            remote_handle,
            indices,
        )
        return (local_handle, remote_handle, xfer_handle)

    def _post_read_barrier(self) -> None:
        """Correctness fence: prevents overwrite-while-remote-read race.

        We avoid `torch.distributed.monitored_barrier` because it
        calls `get_backend(group)` which fails for stateless groups
        (elastic EP).  An async `all_reduce` + `wait(timeout)`
        works with both regular and stateless groups and provides
        equivalent timeout detection.
        """
        _dummy = torch.zeros(1, dtype=torch.int32)
        work = torch.distributed.all_reduce(
            _dummy, group=self._cpu_group, async_op=True
        )
        work.wait(timeout=timedelta(minutes=5))

    def execute(self) -> None:
        assert self._layer_idx is not None or not self._xfer_entries, (
            "set_transfer_context() must be called before execute() "
            "if any add_recv() calls were made"
        )
        try:
            self._wait_for_all_transfers([x[2] for x in self._xfer_entries])

            self._post_read_barrier()
        finally:
            for local_h, remote_h, xfer_h in self._xfer_entries:
                with contextlib.suppress(Exception):
                    self._nixl_wrapper.release_xfer_handle(xfer_h)
                with contextlib.suppress(Exception):
                    self._nixl_wrapper.release_dlist_handle(local_h)
                with contextlib.suppress(Exception):
                    self._nixl_wrapper.release_dlist_handle(remote_h)
            self._xfer_entries.clear()
            self._expert_to_src_row = None
            self._layer_idx = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            for local_h, remote_h, xfer_h in self._xfer_entries:
                with contextlib.suppress(Exception):
                    self._nixl_wrapper.release_xfer_handle(xfer_h)
                with contextlib.suppress(Exception):
                    self._nixl_wrapper.release_dlist_handle(local_h)
                with contextlib.suppress(Exception):
                    self._nixl_wrapper.release_dlist_handle(remote_h)
        with contextlib.suppress(Exception):
            for descs in self._registered_descs:
                with contextlib.suppress(Exception):
                    self._nixl_wrapper.deregister_memory(descs)
            self._registered_descs.clear()
        with contextlib.suppress(Exception):
            for agent_name in self._remote_agents.values():
                with contextlib.suppress(Exception):
                    self._nixl_wrapper.remove_remote_agent(agent_name)
            self._remote_agents.clear()


class PyNcclEplbCommunicator(EplbCommunicator):
    """EPLB communicator backed by PyNcclCommunicator using ncclSend/ncclRecv."""

    def __init__(
        self,
        pynccl_comm: PyNcclCommunicator,
        stream: torch.Stream | None = None,
    ) -> None:
        self._pynccl_comm = pynccl_comm
        self._stream = stream
        self._group_started = False
        self._log_initialized()

    def _ensure_group_started(self) -> None:
        if not self._group_started:
            self._pynccl_comm.group_start()
            self._group_started = True

    def add_send(
        self,
        tensors: list[torch.Tensor],
        dst_rank: int,
        expert_id: int,  # unused by this backend
    ) -> None:
        self._ensure_group_started()
        for tensor in tensors:
            self._pynccl_comm.send(tensor, dst_rank, stream=self._stream)

    def add_recv(
        self,
        tensors: list[torch.Tensor],
        src_rank: int,
        expert_id: int,  # unused by this backend
    ) -> None:
        self._ensure_group_started()
        for tensor in tensors:
            self._pynccl_comm.recv(tensor, src_rank, stream=self._stream)

    def execute(self) -> None:
        if self._group_started:
            self._pynccl_comm.group_end()
            self._group_started = False


def eplb_group_in_nvlink_domain(
    group_coordinator: GroupCoordinator, device: torch.device
) -> bool:
    """Whether all ranks of the EPLB group share one NVLink domain: fully
    NVLink-connected GPUs on one node, or one MNNVL domain across nodes.
    Collective over the group's CPU process group."""
    from vllm.distributed.device_communicators.custom_all_reduce import (
        _group_can_attempt_mnnvl,
    )

    if not current_platform.is_cuda():
        return False
    cpu_group = group_coordinator.cpu_group
    if all(in_the_same_node_as(cpu_group, source_rank=0)):
        physical_ids = [0] * cpu_group.size()
        torch.distributed.all_gather_object(
            physical_ids,
            current_platform.visible_device_id_to_physical_device_id(device.index),
            group=cpu_group,
        )
        return current_platform.is_fully_connected(physical_ids)
    return _group_can_attempt_mnnvl(cpu_group, device)


def select_eplb_communicator(
    *,
    in_nvlink_domain: bool,
    nixl_available: bool,
    use_async: bool,
    nixl_eplb_broken: bool = False,
) -> str:
    """Automatic EPLB communicator for a static (non-elastic) CUDA EP group.

    - One NVLink domain (incl. MNNVL): ``symm_mem``; senders push expert rows
      straight into the receivers' buffers over NVLink.
    - Otherwise ``nixl`` (RDMA reads) when NIXL is available and its EPLB
      transfers work on this platform. On Rubin (VR, sm_107) the first real
      NIXL/UCX expert-weight read segfaults in UCX, so there it raises.
    - Otherwise ``torch_gloo`` for synchronous EPLB only: async gloo transfers
      never land under serving load.
    Raises when no working communicator exists instead of picking one that
    cannot work.
    """
    if in_nvlink_domain:
        return "symm_mem"
    if nixl_eplb_broken:
        raise ValueError(
            "No working EPLB communicator: the EP group spans more than one "
            "NVLink domain (symm_mem needs one) and NIXL EPLB transfers crash "
            "on this platform (UCX segfault on the first expert-weight read, "
            "Rubin/VR). Keep all EP ranks in one NVLink domain (MNNVL), or set "
            "eplb_config.communicator explicitly."
        )
    if nixl_available:
        return "nixl"
    if not use_async:
        return "torch_gloo"
    raise ValueError(
        "No working EPLB communicator for async EPLB: the EP group spans "
        "more than one NVLink domain (symm_mem needs one) and NIXL is not "
        "available. Install NIXL, set eplb_config.use_async=false, or set "
        "eplb_config.communicator explicitly."
    )


class SymmMemEplbCommunicator(EplbCommunicator):
    """Push expert rows into peers' receive buffers over symmetric memory.

    Senders copy from their live weights into the receiver's `expert_buffer`
    row, which every rank derives from the global placements; `execute` is
    collective. CPU barriers only: GPU spin barriers can deadlock MegaMoE
    cooperative launches.
    """

    def __init__(
        self,
        group_coordinator: GroupCoordinator,
        layer: Sequence[torch.Tensor],
    ) -> None:
        import torch.distributed._symmetric_memory as symm_mem

        ep_group = group_coordinator.device_group
        device = layer[0].device
        if not current_platform.is_cuda():
            raise ValueError("symm_mem EPLB requires CUDA")
        if not eplb_group_in_nvlink_domain(group_coordinator, device):
            raise ValueError(
                "symm_mem EPLB requires all EP ranks in one NVLink domain "
                "(MNNVL across nodes); use nixl or torch_gloo instead."
            )

        # One buffer and one rendezvous cover all of the layer's tensors.
        offsets = [0, *itertools.accumulate(round_up(w.nbytes, 256) for w in layer)]

        def as_layer(buffer: torch.Tensor) -> list[torch.Tensor]:
            return [
                buffer[o : o + w.nbytes].view(w.dtype).view(w.shape)
                for o, w in zip(offsets, layer)
            ]

        buffer = symm_mem.empty(offsets[-1], dtype=torch.uint8, device=device)
        # For MNNVL, rendezvous is what confirms all ranks share one NVLink domain.
        self._handle = symm_mem.rendezvous(buffer, ep_group.group_name)
        self._peer_buffers = [
            as_layer(self._handle.get_buffer(rank, buffer.shape, torch.uint8))
            for rank in range(ep_group.size())
        ]
        self._buffer = as_layer(buffer)

        self._stream = None
        self._group_coordinator = group_coordinator
        self._recv_rows: Sequence[dict[int, int]] = []
        self._sends: list[tuple[list[torch.Tensor], int, int]] = []
        self._peer_base: np.ndarray | None = None
        self._log_initialized()

    @property
    def needs_profile_buffer_reservation(self) -> bool:
        return False

    @property
    def needs_recv_rows(self) -> bool:
        return True

    @property
    def owned_expert_buffer(self) -> list[torch.Tensor]:
        return self._buffer

    def set_transfer_context(
        self,
        old_indices: np.ndarray,
        layer_idx: int,
        recv_rows: Sequence[dict[int, int]] | None = None,
    ) -> None:
        assert recv_rows is not None
        self._recv_rows = recv_rows

    def add_send(
        self, tensors: list[torch.Tensor], dst_rank: int, expert_id: int
    ) -> None:
        row = self._recv_rows[dst_rank][expert_id]
        self._sends.append((tensors, dst_rank, row))

    def add_recv(
        self, tensors: list[torch.Tensor], src_rank: int, expert_id: int
    ) -> None:
        # No-op: senders push into this rank's buffer in execute().
        pass

    def execute(self) -> None:
        with device_stream(self._stream):
            self._barrier()  # Every peer's buffer rows are free to overwrite.
            for tensors, dst_rank, row in self._sends:
                for src, peer in zip(tensors, self._peer_buffers[dst_rank]):
                    peer[row].copy_(src, non_blocking=True)
            self._barrier()  # Every push has landed in its receiver's buffer.
        self._sends.clear()

    def _push_ce_streams(self, n: int) -> None:
        """Round-robin the row copies over `n` side streams (copy engines)."""
        cur = torch.accelerator.current_stream()
        if getattr(self, "_side_streams", None) is None or len(self._side_streams) != n:
            self._side_streams = [
                torch.cuda.Stream(device=cur.device) for _ in range(n)
            ]
        start = torch.cuda.Event()
        start.record(cur)
        for s in self._side_streams:
            s.wait_event(start)
        for i, (tensors, dst_rank, row) in enumerate(self._sends):
            with torch.cuda.stream(self._side_streams[i % n]):
                for src, peer in zip(tensors, self._peer_buffers[dst_rank]):
                    peer[row].copy_(src, non_blocking=True)
        for s in self._side_streams:
            done = torch.cuda.Event()
            done.record(s)
            cur.wait_event(done)

    def _push_sm(self) -> None:
        """One SM copy launch per weight tensor over all (src row, peer row)
        pairs: plain loads/stores through the symmetric-memory peer mappings.
        Tensors whose rows are not whole 4-byte words go through copy_."""
        if not self._sends:
            return
        dev = self._buffer[0].device
        for t in range(len(self._buffer)):
            src_ptrs = [s[0][t].data_ptr() for s in self._sends]
            dst_ptrs = [
                self._peer_buffers[d][t][row].data_ptr() for _, d, row in self._sends
            ]
            nbytes = self._sends[0][0][t].nbytes
            if nbytes % 4 or any(p % 4 for p in src_ptrs + dst_ptrs):
                for tensors, dst_rank, row in self._sends:
                    self._peer_buffers[dst_rank][t][row].copy_(
                        tensors[t], non_blocking=True
                    )
                continue
            # Pinned staging: a pageable host tensor would make the H2D copy
            # (and so the launch) wait for the stream.
            ptrs = async_tensor_h2d(src_ptrs + dst_ptrs, dev, torch.int64)
            _launch_ptr_copy(ptrs, len(src_ptrs), nbytes)

    def execute_gpu_ordered(self) -> None:
        """`execute` with no host synchronization (sync EPLB fast
        path): the two barriers are symmetric-memory GPU barriers on the
        current stream and the pushes are one SM pointer-copy launch per weight
        tensor, so a whole rearrangement is enqueued without the host waiting
        on the device. Same rows to the same buffer rows as `execute`.

        Only for sync rearrangement: every EP rank runs the same sequence of
        executes on its main stream, after its last forward, so a GPU barrier
        cannot wait on a peer's cooperative MegaMoE launch."""
        self._handle.barrier()  # every peer has applied its previous layer
        self._push_sm()
        self._handle.barrier()  # every push has landed in its receiver's buffer
        self._sends.clear()

    def execute_gpu_ordered_rows(
        self,
        weights: Sequence[torch.Tensor],
        src_rows: np.ndarray,
        dst_ranks: np.ndarray,
        dst_rows: np.ndarray,
    ) -> None:
        """`execute_gpu_ordered` for row sends given as index arrays: push
        ``weights[t][src_rows[i]]`` into buffer row ``dst_rows[i]`` of rank
        ``dst_ranks[i]`` for every tensor ``t``. Pointers are computed from
        the tensors' base addresses (contiguous rows), so no per-row tensor
        views or Python loops are built; one pinned H2D for all tensors."""
        self._handle.barrier()  # every peer has applied its previous layer
        n = int(src_rows.shape[0])
        if n:
            if self._peer_base is None:
                self._peer_base = np.array(
                    [[b.data_ptr() for b in peer] for peer in self._peer_buffers],
                    dtype=np.int64,
                )
            row_bytes = [b.nbytes // b.shape[0] for b in self._buffer]
            fast = [
                w.is_contiguous()
                and w.nbytes // w.shape[0] == rb
                and rb % 4 == 0
                and w.data_ptr() % 4 == 0
                and not (self._peer_base[:, t] % 4).any()
                for t, (w, rb) in enumerate(zip(weights, row_bytes))
            ]
            ptrs_np = np.empty((len(weights), 2 * n), dtype=np.int64)
            for t, (w, rb) in enumerate(zip(weights, row_bytes)):
                ptrs_np[t, :n] = w.data_ptr() + src_rows * rb
                ptrs_np[t, n:] = self._peer_base[dst_ranks, t] + dst_rows * rb
            ptrs = async_tensor_h2d(ptrs_np, weights[0].device, torch.int64)
            for t, (w, rb) in enumerate(zip(weights, row_bytes)):
                if fast[t]:
                    _launch_ptr_copy(ptrs[t], n, rb)
                else:  # rows that are not whole 4-byte words: copy engine
                    for i in range(n):
                        self._peer_buffers[int(dst_ranks[i])][t][
                            int(dst_rows[i])
                        ].copy_(w[int(src_rows[i])], non_blocking=True)
        self._handle.barrier()  # every push has landed in its receiver's buffer

    def warmup_gpu_ordered(self) -> None:
        """Compile the push kernel and initialize the GPU barrier (collective;
        called once at communicator creation, before serving): a one-row copy
        of this rank's own buffer row onto itself, between two barriers."""
        row = self._buffer[0][0]
        if row.nbytes % 4 == 0 and row.data_ptr() % 4 == 0:
            ptrs = async_tensor_h2d(
                [row.data_ptr(), row.data_ptr()], row.device, torch.int64
            )
            _launch_ptr_copy(ptrs, 1, row.nbytes)
        self._handle.barrier()
        self._handle.barrier()

    def _barrier(self) -> None:
        with gpu_sync_allowed():
            torch.accelerator.current_stream().synchronize()
        self._group_coordinator.cpu_all_reduce_(torch.zeros(1, dtype=torch.int32))


_PTR_COPY_KERNEL = None


def _launch_ptr_copy(ptrs: torch.Tensor, n: int, nbytes: int) -> None:
    """Copy `nbytes` from ptrs[i] to ptrs[n + i] for i < n, one launch."""
    global _PTR_COPY_KERNEL
    import triton
    import triton.language as tl

    if _PTR_COPY_KERNEL is None:

        # n and nwords vary per call: no value specialization, so the kernel
        # compiled at warmup is the one every rearrangement runs
        # (specializing on n == 1 / nwords % 16 re-JITs 0.2-0.4 s mid-stall).
        @triton.jit(do_not_specialize=["n", "nwords"])
        def _ptr_copy(ptrs, n, nwords, BLOCK: tl.constexpr):
            i = tl.program_id(0)
            offs = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < nwords
            src = tl.load(ptrs + i).to(tl.pointer_type(tl.int32))
            dst = tl.load(ptrs + n + i).to(tl.pointer_type(tl.int32))
            v = tl.load(src + offs, mask=mask)
            tl.store(dst + offs, v, mask=mask)

        _PTR_COPY_KERNEL = _ptr_copy
    # 4-byte words; every EPLB row length here is a multiple of 4 bytes
    assert nbytes % 4 == 0, nbytes
    nwords = nbytes // 4
    block = 4096  # 16 KiB per program
    _PTR_COPY_KERNEL[(n, triton.cdiv(nwords, block))](ptrs, n, nwords, BLOCK=block)


def create_eplb_communicator(
    group_coordinator: GroupCoordinator,
    backend: str,
    expert_weights: Sequence[Sequence[torch.Tensor]],
    expert_buffer: Sequence[torch.Tensor] | None,
) -> EplbCommunicator:
    """Create an EPLB communicator for the given backend.

    Args:
        group_coordinator: Process-group coordinator that provides the
            device and CPU communication groups.
        backend: Communicator backend name (`"torch_nccl"`,
            `"torch_gloo"`, `"pynccl"`, `"nixl"`, or `"symm_mem"`).
            Falls back to `"torch_nccl"` when *None*.
            Stateless (elastic EP) groups support `"torch_nccl"`,
            `"pynccl"`, and `"nixl"`; `"torch_nccl"` is silently
            promoted to `"pynccl"`.  When tensors reside on CPU,
            `"torch_gloo"` or
            `"torch_nccl"` are used via the CPU process group.
        expert_weights: Expert weight tensors for *all* MoE layers.
            Shape `(num_layers)(num_tensors_per_layer)`.
            NixlEplbCommunicator registers all layers with NIXL for
            zero-copy RDMA reads.
        expert_buffer: Pre-allocated receive buffer tensors (one per
            weight tensor in a single layer). `symm_mem` ignores it and
            uses its own `owned_expert_buffer`.

    """
    first_layer = expert_weights[0] if expert_weights else []
    tensor_device_type = first_layer[0].device.type if first_layer else "cpu"
    torch_group = (
        group_coordinator.cpu_group
        if tensor_device_type == "cpu"
        else group_coordinator.device_group
    )

    def _create_pynccl() -> EplbCommunicator:
        if tensor_device_type == "cpu":
            raise RuntimeError(
                "EPLB communicator 'pynccl' supports only cuda-like devices "
                f"(got {tensor_device_type})."
            )
        unsupported_dtypes = sorted(
            {
                tensor.dtype
                for tensor in first_layer
                if not ncclDataTypeEnum.supports_torch_dtype(tensor.dtype)
            },
            key=str,
        )
        if unsupported_dtypes:
            raise RuntimeError(
                "EPLB communicator 'pynccl' requested but expert weights contain "
                "unsupported dtypes: "
                f"({', '.join(str(dtype) for dtype in unsupported_dtypes)})."
            )

        device_comm = group_coordinator.device_communicator
        pynccl_comm = (
            getattr(device_comm, "pynccl_comm", None)
            if device_comm is not None
            else None
        )
        if pynccl_comm is None or pynccl_comm.disabled or not pynccl_comm.available:
            raise RuntimeError("EPLB communicator 'pynccl' requested but unavailable.")
        try:
            return PyNcclEplbCommunicator(pynccl_comm=pynccl_comm)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize PyNcclEplbCommunicator ({exc})."
            ) from exc

    is_stateless = isinstance(group_coordinator, StatelessGroupCoordinator)
    if is_stateless and backend != "nixl":
        if backend not in ("torch_nccl", "pynccl"):
            raise ValueError(
                f"Elastic EP requires 'torch_nccl', 'pynccl', or 'nixl' "
                f"EPLB communicator (got '{backend}')."
            )
        if backend == "torch_nccl":
            logger.warning(
                "Stateless elastic EP requires PyNCCL backend. "
                "Forcing EPLB communicator to 'pynccl'."
            )
            backend = "pynccl"
        return _create_pynccl()

    if backend == "symm_mem":
        return SymmMemEplbCommunicator(group_coordinator, first_layer)
    elif backend == "nixl":
        if not has_nixl():
            raise RuntimeError(
                "EPLB communicator 'nixl' requested but NIXL is unavailable."
            )
        if not (current_platform.is_cuda_alike() and tensor_device_type != "cpu"):
            raise RuntimeError(
                "EPLB communicator 'nixl' supports only cuda-like devices "
                f"(got {tensor_device_type})."
            )
        assert expert_buffer is not None
        try:
            return NixlEplbCommunicator(
                cpu_group=group_coordinator.cpu_group,
                all_expert_weights=expert_weights,
                expert_buffer=expert_buffer,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize NixlEplbCommunicator ({exc})."
            ) from exc
    elif backend == "torch_gloo":
        return TorchDistGlooStagedEplbCommunicator(
            cpu_group=group_coordinator.cpu_group,
        )
    elif backend == "torch_xccl":
        return TorchDistXCCLStagedEplbCommunicator(ep_group=torch_group)
    elif backend == "torch_nccl":
        return TorchDistNcclEplbCommunicator(ep_group=torch_group)
    elif backend == "pynccl":
        return _create_pynccl()
    raise ValueError(f"Unknown EPLB communicator backend: {backend}")
