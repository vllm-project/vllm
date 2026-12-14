# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 combine for the all-gather / reduce-scatter MoE all2all backend.

Replaces the reduce-scatter of the expert outputs: each rank quantizes the
partial outputs it holds for the other ranks to FP8 with one fp32 scale per
row and 128 columns, the rows are exchanged with one all-to-all, and each rank
adds its own rows (not quantized) and the dequantized peer rows in fp32, in
rank order. Lossy; opt in with `VLLM_MOE_AG_RS_FP8_COMBINE`. CUDA graph
capturable. Used by `CudaCommunicator.moe_combine`, after the batch-invariant
and the ROCm AITER custom reduce-scatter paths (the latter only in FULL CUDA
graphs of uniform batches), and by `Fp8ColumnCombine`.
"""

from functools import cache
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import current_stream

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

GROUP_SIZE = 128
_GROUPS_PER_PROGRAM = 8


def fp8_combine_supported(x: torch.Tensor) -> bool:
    """Whether `fp8_combine` handles `x` (same on every rank of a combine)."""
    return (
        x.dim() == 2
        and x.shape[1] % GROUP_SIZE == 0
        and x.shape[0] >= envs.VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS
    )


@triton.jit
def _quant_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    x_stride,
    q_stride,
    s_stride,
    hidden_size,
    skip_start,
    skip_rows,
    FP8_MAX: tl.constexpr,
    GROUP: tl.constexpr,
    GROUPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    src = tl.where(row < skip_start, row, row + skip_rows)
    groups = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    cols = groups[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
    mask = cols < hidden_size
    x = tl.load(x_ptr + src * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12) / FP8_MAX
    q = tl.clamp(x / scale[:, None], -FP8_MAX, FP8_MAX)
    tl.store(q_ptr + row * q_stride + cols, q.to(q_ptr.dtype.element_ty), mask=mask)
    tl.store(s_ptr + row * s_stride + groups, scale, mask=groups * GROUP < hidden_size)


@triton.jit
def _dequant_sum_kernel(
    own_ptr,
    q_ptr,
    s_ptr,
    out_ptr,
    own_stride,
    q_stride,
    s_stride,
    out_stride,
    num_rows,
    hidden_size,
    rank,
    WORLD_SIZE: tl.constexpr,
    GROUP: tl.constexpr,
    GROUPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    groups = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    cols = groups[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
    mask = cols < hidden_size
    acc = tl.zeros((GROUPS, GROUP), dtype=tl.float32)
    for peer in tl.static_range(WORLD_SIZE):
        if peer == rank:
            own = tl.load(own_ptr + row * own_stride + cols, mask=mask, other=0.0)
            acc += own.to(tl.float32)
        else:
            src = tl.where(peer > rank, peer - 1, peer) * num_rows + row
            q = tl.load(q_ptr + src * q_stride + cols, mask=mask, other=0.0)
            s = tl.load(
                s_ptr + src * s_stride + groups,
                mask=groups * GROUP < hidden_size,
                other=0.0,
            )
            acc += q.to(tl.float32) * s[:, None]
    tl.store(
        out_ptr + row * out_stride + cols, acc.to(out_ptr.dtype.element_ty), mask=mask
    )


def _split(packed: torch.Tensor, hidden_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 values and fp32 scales of rows packed as [values | scales] bytes."""
    values = packed[:, :hidden_size].view(current_platform.fp8_dtype())
    return values, packed[:, hidden_size:].view(torch.float32)


def quantize_rows(
    x: torch.Tensor, skip_start: int = 0, skip_rows: int = 0
) -> torch.Tensor:
    """Pack each row of `x`, except rows `skip_start:skip_start + skip_rows`, as
    FP8 values followed by one fp32 scale per `GROUP_SIZE` columns."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        get_fp8_min_max,
    )

    num_rows, hidden_size = x.shape[0] - skip_rows, x.shape[1]
    packed = torch.empty(
        (num_rows, hidden_size + 4 * hidden_size // GROUP_SIZE),
        dtype=torch.uint8,
        device=x.device,
    )
    if num_rows:
        q, s = _split(packed, hidden_size)
        grid = (num_rows, triton.cdiv(hidden_size // GROUP_SIZE, _GROUPS_PER_PROGRAM))
        _quant_kernel[grid](
            x,
            q,
            s,
            x.stride(0),
            q.stride(0),
            s.stride(0),
            hidden_size,
            skip_start,
            skip_rows,
            FP8_MAX=get_fp8_min_max()[1],
            GROUP=GROUP_SIZE,
            GROUPS=_GROUPS_PER_PROGRAM,
        )
    return packed


def dequant_sum(
    own: torch.Tensor,
    received: torch.Tensor,
    world_size: int,
    rank: int,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum `own` and the packed rows `received` from every other rank
    (`own.shape[0]` rows each, in rank order) in fp32, in rank order."""
    num_rows, hidden_size = own.shape
    if output is None:
        output = torch.empty_like(own)
    assert output.shape == own.shape and output.stride(1) == 1
    if num_rows:
        q, s = _split(received, hidden_size)
        grid = (num_rows, triton.cdiv(hidden_size // GROUP_SIZE, _GROUPS_PER_PROGRAM))
        _dequant_sum_kernel[grid](
            own,
            q,
            s,
            output,
            own.stride(0),
            q.stride(0),
            s.stride(0),
            output.stride(0),
            num_rows,
            hidden_size,
            rank,
            WORLD_SIZE=world_size,
            GROUP=GROUP_SIZE,
            GROUPS=_GROUPS_PER_PROGRAM,
        )
    return output


def exchange_rows(
    pynccl_comm: "PyNcclCommunicator",
    packed: torch.Tensor,
    sizes: list[int],
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """Send each other rank its rows of `packed` (`quantize_rows` of rows split
    by `sizes`, without this rank's) and receive this rank's rows from every
    other rank, in rank order."""
    rank, world_size = pynccl_comm.rank, pynccl_comm.world_size
    num_rows = sizes[rank]
    received = packed.new_empty(((world_size - 1) * num_rows, packed.shape[1]))
    recv_sizes = [0 if peer == rank else num_rows for peer in range(world_size)]
    send_sizes = [0 if peer == rank else size for peer, size in enumerate(sizes)]
    pynccl_comm.all_to_all_single(received, packed, recv_sizes, send_sizes, stream)
    return received


def fp8_combine(
    pynccl_comm: "PyNcclCommunicator",
    hidden_states: torch.Tensor,
    sizes: list[int],
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce-scatter `hidden_states` (rows split by `sizes`) with the peer
    contributions sent as FP8."""
    rank, world_size = pynccl_comm.rank, pynccl_comm.world_size
    num_rows, start = sizes[rank], sum(sizes[:rank])
    packed = quantize_rows(hidden_states, start, num_rows)
    received = exchange_rows(pynccl_comm, packed, sizes)
    own = hidden_states.narrow(0, start, num_rows)
    return dequant_sum(own, received, world_size, rank, output)


@cache
def column_combine_stream(device: torch.device) -> torch.cuda.Stream:
    """The stream to overlap `Fp8ColumnCombine` blocks on, one per device.
    Create it before CUDA graph capture."""
    _, greatest = torch.cuda.Stream.priority_range()
    return torch.cuda.Stream(device=device, priority=greatest)


class Fp8ColumnCombine:
    """`fp8_combine` into `output` of expert outputs computed one block of
    columns at a time. Block `i` is a contiguous [rows, width] tensor with
    columns `i * width:(i + 1) * width` of all the rows (rows split by `sizes`),
    where `width = output.shape[1] // num_blocks` is a multiple of `GROUP_SIZE`:
    the result and the bytes exchanged are those of `fp8_combine` of the whole
    tensor.

    `add` with a stream combines the block on that stream right away,
    overlapping the computation of the next block; that computation first waits
    for the block to be quantized, so that the all-to-all is not held up behind
    it. The stream shares the communicator of the current stream, which issues
    no collectives until `finish`. `finish` combines the other blocks with one
    all-to-all on the current stream, then has the current stream wait for the
    overlapped blocks. CUDA graph capturable.
    """

    def __init__(
        self,
        pynccl_comm: "PyNcclCommunicator",
        sizes: list[int],
        output: torch.Tensor,
        num_blocks: int,
    ) -> None:
        assert output.shape[1] % (num_blocks * GROUP_SIZE) == 0
        self.pynccl_comm = pynccl_comm
        self.sizes = sizes
        self.output = output
        self.width = output.shape[1] // num_blocks
        self._start = sum(sizes[: pynccl_comm.rank])
        self._pending: list[tuple[int, torch.Tensor]] = []
        # Tensors read or written on `_stream`, kept until `finish` joins it.
        self._in_use: list[torch.Tensor] = []
        self._stream: torch.cuda.Stream | None = None

    def _quantize(self, block: torch.Tensor) -> torch.Tensor:
        return quantize_rows(block, self._start, self.sizes[self.pynccl_comm.rank])

    def _dequant_sum(
        self, index: int, block: torch.Tensor, received: torch.Tensor
    ) -> None:
        rank, world_size = self.pynccl_comm.rank, self.pynccl_comm.world_size
        own = block.narrow(0, self._start, self.sizes[rank])
        output = self.output.narrow(1, index * self.width, self.width)
        dequant_sum(own, received, world_size, rank, output)

    def add(
        self,
        index: int,
        block: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        if stream is None:
            self._pending.append((index, block))
            return
        compute = current_stream()
        stream.wait_stream(compute)
        with torch.cuda.stream(stream):
            packed = self._quantize(block)
            compute.wait_stream(stream)
            received = exchange_rows(self.pynccl_comm, packed, self.sizes, stream)
            self._dequant_sum(index, block, received)
        self._in_use += (block, packed, received)
        self._stream = stream

    def finish(self) -> None:
        if self._pending:
            packed = [self._quantize(block) for _, block in self._pending]
            self.pynccl_comm.group_start()
            received = [exchange_rows(self.pynccl_comm, p, self.sizes) for p in packed]
            self.pynccl_comm.group_end()
            for (index, block), r in zip(self._pending, received):
                self._dequant_sum(index, block, r)
            self._pending.clear()
        if self._stream is not None:
            current_stream().wait_stream(self._stream)
            self._in_use.clear()
            self._stream = None
