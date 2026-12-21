# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's TP all-reduce fused with its sublayer boundary (`residual_norm`).

The branch's bf16 partial rows (and, at the MoE boundary, the shared
expert's) are summed in rank order in fp32 over MNNVL Lamport buffers and
rounded once to bf16, then the boundary runs. Small batches reduce one-shot,
larger ones two-shot; batches over the workspace all-reduce first and run
`residual_norm`. The next projection's input can also be quantized to MXFP8.
"""

import os
from typing import NamedTuple

import torch
import torch.distributed as dist

from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    mxfp8_e4m3_quantize,
)
from vllm.utils.flashinfer import has_flashinfer
from vllm.utils.math_utils import round_up

from .norm import residual_norm

_NUM_LAMPORT_BUFFERS = 3
# Above this many bf16 bytes staged across all ranks two-shot wins (measured on
# 8x B300 at hidden 8192 with one and two rows per token).
_ONESHOT_MAX_BYTES = 1536 * 1024
# Rows per token: the branch, and the shared expert's at the MoE boundary.
_MAX_ROWS = 2
# Larger batches all-reduce and run `residual_norm`.
_MAX_TOKENS = 1024


class Mxfp8Input(NamedTuple):
    """A projection input quantized to MXFP8: E4M3 `data`, a UE8M0 scale per
    32 columns as `[tokens, hidden / 32]` and, if requested, the same scales
    in FlashInfer's 128x4 swizzled layout."""

    data: torch.Tensor
    scale: torch.Tensor
    scale_swizzled: torch.Tensor | None


class ErgoAllReduceWorkspace:
    """Multicast Lamport buffers and generation flags of the fused kernels."""

    @classmethod
    def create(
        cls, group: dist.ProcessGroup, hidden_size: int, max_tokens: int
    ) -> "ErgoAllReduceWorkspace | None":
        if os.environ.get("ERGO_DISABLE_MNNVL_AR", "0") == "1":
            return None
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
        return cls(group, hidden_size, max_tokens)

    def __init__(
        self, group: dist.ProcessGroup, hidden_size: int, max_tokens: int
    ) -> None:
        from flashinfer.comm.mnnvl import McastGPUBuffer, TorchDistBackend

        self.world_size = group.size()
        self.rank = dist.get_rank(group)
        self.max_tokens = min(max_tokens, _MAX_TOKENS)
        self.rank_row_bytes = self.world_size * hidden_size * 2
        self.oneshot_max_bytes = int(
            os.environ.get("ERGO_ONESHOT_MAX_BYTES", str(_ONESHOT_MAX_BYTES))
        )
        # One-shot stages every rank's rows; two-shot two stages (scatter,
        # broadcast) of every owned token's rows from every rank.
        buffer_bytes = max(
            self.oneshot_max_bytes,
            2
            * round_up(self.max_tokens, self.world_size)
            * _MAX_ROWS
            * hidden_size
            * 2,
        )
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
        self.local_ptr = self.buffer.get_unicast_ptr(self.rank)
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

    def one_shot(self, num_tokens: int, rows: int) -> bool:
        return num_tokens * rows * self.rank_row_bytes <= self.oneshot_max_bytes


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
    mxfp8: bool = False,
    mxfp8_swizzled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, Mxfp8Input | None]:
    """`residual_norm` of the TP all-reduced `branch` and `shared` partial
    rows, and with `mxfp8` the next input quantized as by
    `mxfp8_e4m3_quantize`, with swizzled scales too if `mxfp8_swizzled`."""
    num_tokens, hidden_size = branch.shape
    if workspace is None or num_tokens > workspace.max_tokens:
        if shared is None:
            branch = tensor_model_parallel_all_reduce(branch)
        else:
            # One 2-D all-reduce sums both partial outputs.
            branch, shared = tensor_model_parallel_all_reduce(
                torch.cat((branch, shared))
            ).chunk(2)
        residual_out, next_input = residual_norm(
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
        quantized = None
        if mxfp8:
            quantized = Mxfp8Input(
                *mxfp8_e4m3_quantize(next_input),
                mxfp8_e4m3_quantize(next_input, True)[1] if mxfp8_swizzled else None,
            )
        return residual_out, next_input, quantized
    residual_out = torch.empty_like(residual)
    next_input = torch.empty_like(branch)
    quantized = None
    if mxfp8:
        scale_cols = hidden_size // MXFP8_BLOCK_SIZE
        quantized = Mxfp8Input(
            torch.empty_like(branch, dtype=torch.float8_e4m3fn),
            branch.new_empty((num_tokens, scale_cols), dtype=torch.uint8),
            branch.new_empty(round_up(num_tokens, 128) * scale_cols, dtype=torch.uint8)
            if mxfp8_swizzled
            else None,
        )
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
        *(quantized or (None, None, None)),
        workspace.buffer_ptrs,
        workspace.flags,
        workspace.multicast_ptr,
        workspace.local_ptr,
        workspace.world_size,
        workspace.rank,
        workspace.one_shot(num_tokens, 1 if shared is None else 2),
    )
    return residual_out, next_input, quantized
