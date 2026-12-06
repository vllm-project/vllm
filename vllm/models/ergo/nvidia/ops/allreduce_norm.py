# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's TP all-reduce fused with its sublayer boundary (`residual_norm`).

Each rank pushes its bf16 partial rows (the branch, and the shared expert's
at the MoE boundary) into every rank's Lamport buffer in one shot; every rank
sums them in rank order in fp32, rounds once to bf16 and runs the boundary in
the same kernel. Larger batches all-reduce first and run `residual_norm`.
"""

import torch
import torch.distributed as dist

from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.utils.flashinfer import has_flashinfer
from vllm.utils.math_utils import round_up

from .norm import residual_norm

_NUM_LAMPORT_BUFFERS = 3
# The bf16 rows staged across all ranks per call, at most (branch and shared).
_ONESHOT_MAX_BYTES = 3200 * 1024


class ErgoAllReduceWorkspace:
    """Multicast Lamport buffers and generation flags of the fused kernel."""

    @classmethod
    def create(
        cls, group: dist.ProcessGroup, hidden_size: int
    ) -> "ErgoAllReduceWorkspace | None":
        if (
            group.size() not in (2, 4, 8)
            or hidden_size % 256
            or hidden_size > 8192
            or not hasattr(torch.ops._C, "ergo_allreduce_norm")
            or not has_flashinfer()
        ):
            return None
        from flashinfer.comm.mnnvl import (
            TorchDistBackend,
            all_ranks_agree,
            is_multicast_supported,
        )

        device = torch.accelerator.current_device_index()
        supported = torch.cuda.get_device_capability(device)[0] in (9, 10)
        supported = supported and is_multicast_supported(device)
        if not all_ranks_agree(TorchDistBackend(group=group), supported):
            return None
        return cls(group, hidden_size)

    def __init__(self, group: dist.ProcessGroup, hidden_size: int) -> None:
        from flashinfer.comm.mnnvl import McastGPUBuffer, TorchDistBackend

        self.world_size = group.size()
        self.rank = dist.get_rank(group)
        self.row_bytes = self.world_size * hidden_size * 2
        buffer_bytes = round_up(_ONESHOT_MAX_BYTES, 32)
        device = torch.device("cuda", torch.accelerator.current_device_index())
        # FlashInfer only maps the multicast memory; the Lamport protocol and
        # its flags are ours.
        self.buffer = McastGPUBuffer(
            _NUM_LAMPORT_BUFFERS * buffer_bytes,
            self.world_size,
            self.rank,
            device,
            TorchDistBackend(group=group),
        )
        self.multicast_ptr = self.buffer.get_multicast_ptr()
        if not self.multicast_ptr:
            raise RuntimeError("Ergo all-reduce requires NVLink multicast")
        self.buffer_ptrs = self.buffer.get_buffer_ptrs_dev()
        self.buffer.lamport_initialize(self.rank, torch.float32)
        # [current, dirty, bytes per buffer, dirty stages, bytes to clear x4,
        # arrival count]
        self.flags = torch.tensor(
            [0, 2, buffer_bytes, 0, 0, 0, 0, 0, 0],
            dtype=torch.uint32,
            device=device,
        )
        torch.accelerator.synchronize()
        dist.barrier(group=group)

    def fits(self, num_tokens: int, rows: int) -> bool:
        return num_tokens * rows * self.row_bytes <= _ONESHOT_MAX_BYTES


def allreduce_residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    workspace: ErgoAllReduceWorkspace | None,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`residual_norm` of the TP all-reduced `branch` and `shared` partial
    rows."""
    rows = 1 if shared is None else 2
    if workspace is None or not workspace.fits(branch.shape[0], rows):
        branch = tensor_model_parallel_all_reduce(branch)
        if shared is not None:
            shared = tensor_model_parallel_all_reduce(shared)
        return residual_norm(
            branch,
            residual,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
            eps,
            shared=shared,
            shared_scale=shared_scale,
        )
    residual_out = torch.empty_like(residual)
    next_input = torch.empty_like(branch)
    torch.ops._C.ergo_allreduce_norm(
        branch.contiguous(),
        None if shared is None else shared.contiguous(),
        shared_scale,
        post_weight,
        branch_coef,
        residual_coef,
        residual,
        next_weight,
        eps,
        residual_out,
        next_input,
        workspace.buffer_ptrs,
        workspace.flags,
        workspace.multicast_ptr,
        workspace.world_size,
        workspace.rank,
    )
    return residual_out, next_input
