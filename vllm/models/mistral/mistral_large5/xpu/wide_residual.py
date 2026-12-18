# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wide residual streams for ML5 on Intel XPU."""

from typing import NamedTuple

import torch
from torch import nn

import vllm.envs as envs
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _rms_norm_store(
    mix: tl.tensor,
    weight_ptr: tl.tensor,
    out_ptr: tl.tensor,
    cols: tl.tensor,
    mask: tl.tensor,
    row: tl.tensor,
    out_row_stride: tl.tensor,
    eps: tl.tensor,
    HIDDEN_SIZE: tl.constexpr,
) -> None:
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    x = mix.to(w.dtype).to(tl.float32)
    variance = tldevice.div_rn(
        tl.sum(x * x, axis=0), tl.full([], HIDDEN_SIZE, tl.float32)
    )
    out = (x * tldevice.rsqrt(variance + eps) * w.to(tl.float32)).to(w.dtype)
    tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)


@triton.jit
def _fused_wide_read_rms_norm_kernel(
    streams_ptr: tl.tensor,
    read_logit_ptr: tl.tensor,
    weight_ptr: tl.tensor,
    out_ptr: tl.tensor,
    read_logit2_ptr: tl.tensor,
    weight2_ptr: tl.tensor,
    out2_ptr: tl.tensor,
    update_ptr: tl.tensor,
    extra_update_ptr: tl.tensor,
    write_logit_ptr: tl.tensor,
    retention_logit_ptr: tl.tensor,
    new_streams_ptr: tl.tensor,
    streams_row_stride: tl.tensor,
    out_row_stride: tl.tensor,
    out2_row_stride: tl.tensor,
    update_row_stride: tl.tensor,
    extra_update_row_stride: tl.tensor,
    eps: tl.tensor,
    eps2: tl.tensor,
    max_forget: tl.tensor,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    READ2: tl.constexpr,
    WRITE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    row_ptr = streams_ptr + row * streams_row_stride
    if WRITE:
        update = tl.load(
            update_ptr + row * update_row_stride + cols, mask=mask, other=0.0
        ).to(tl.float32)
        if EXTRA_UPDATE:
            update += tl.load(
                extra_update_ptr + row * extra_update_row_stride + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
    mix = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    mix2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(row_ptr + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
        if WRITE:
            write = tl.sigmoid(tl.load(write_logit_ptr + s)) * 2.0
            retention = tl.fma(
                tl.sigmoid(-tl.load(retention_logit_ptr + s)), -max_forget, 1.0
            )
            x = tl.fma(update, write, x.to(tl.float32) * retention).to(x.dtype)
            tl.store(
                new_streams_ptr
                + row * HIDDEN_SIZE * NUM_STREAMS
                + s * HIDDEN_SIZE
                + cols,
                x,
                mask=mask,
            )
        logit = tl.load(read_logit_ptr + s).to(tl.float32)
        factor = tldevice.div_rn(
            tl.full([], 1.0, tl.float32), 1.0 + tldevice.exp(-logit)
        )
        mix = tl.fma(factor.to(x.dtype).to(tl.float32), x.to(tl.float32), mix)
        if READ2:
            logit2 = tl.load(read_logit2_ptr + s).to(tl.float32)
            factor2 = tldevice.div_rn(
                tl.full([], 1.0, tl.float32), 1.0 + tldevice.exp(-logit2)
            )
            mix2 = tl.fma(factor2.to(x.dtype).to(tl.float32), x.to(tl.float32), mix2)
    _rms_norm_store(
        mix, weight_ptr, out_ptr, cols, mask, row, out_row_stride, eps, HIDDEN_SIZE
    )
    if READ2:
        _rms_norm_store(
            mix2,
            weight2_ptr,
            out2_ptr,
            cols,
            mask,
            row,
            out2_row_stride,
            eps2,
            HIDDEN_SIZE,
        )


def fused_wide_write_read_rms_norm_fake(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    new_streams = (
        torch.empty_like(streams, memory_format=torch.contiguous_format)
        if update is not None
        else streams.new_empty((0,))
    )
    shape = (streams.shape[0], weight.shape[0])
    out = streams.new_empty(shape, dtype=weight.dtype)
    out2 = streams.new_empty(
        shape if read_logit2 is not None else (0,), dtype=weight.dtype
    )
    return new_streams, out, out2


def fused_wide_write_read_rms_norm(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    new_streams, out, out2 = fused_wide_write_read_rms_norm_fake(
        streams,
        update,
        extra_update,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        read_logit2,
        weight2,
        eps2,
    )
    num_tokens, width = streams.shape
    hidden_size = weight.shape[0]
    num_streams = width // hidden_size
    assert streams.stride(1) == 1 and width == num_streams * hidden_size
    if num_tokens == 0:
        return new_streams, out, out2
    write = update is not None
    read2 = read_logit2 is not None
    if not write:
        update = streams
    block_size = triton.next_power_of_2(hidden_size)
    _fused_wide_read_rms_norm_kernel[(num_tokens,)](
        streams,
        read_logit,
        weight,
        out,
        read_logit2 if read2 else read_logit,
        weight2 if read2 else weight,
        out2 if read2 else out,
        update,
        update if extra_update is None else extra_update,
        write_logit if write else read_logit,
        retention_logit if write else read_logit,
        new_streams if write else streams,
        streams.stride(0),
        out.stride(0),
        out2.stride(0) if read2 else out.stride(0),
        update.stride(0),
        0 if extra_update is None else extra_update.stride(0),
        eps,
        eps2 if read2 else eps,
        max_forget if write else 0.0,
        NUM_STREAMS=num_streams,
        HIDDEN_SIZE=hidden_size,
        BLOCK_SIZE=block_size,
        READ2=read2,
        WRITE=write,
        EXTRA_UPDATE=extra_update is not None,
        num_warps=min(max(block_size // 256, 4), 16),
        enable_fp_fusion=False,
    )
    return new_streams, out, out2


direct_register_custom_op(
    op_name="mistral_large5_xpu_fused_wide_write_read_rms_norm",
    op_func=fused_wide_write_read_rms_norm,
    fake_impl=fused_wide_write_read_rms_norm_fake,
)


class WideResidualReadout(nn.Module):
    """Mixes the residual streams into one model-width tensor."""

    def __init__(self, num_residuals: int) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = nn.Parameter(torch.empty(num_residuals, dtype=torch.float32))

    def read(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        factors = torch.sigmoid(self.read_logit.float())
        return torch.matmul(factors.to(residuals.dtype), residuals)

    def read_normed(self, hidden_states: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        return norm(self.read(hidden_states).to(norm.weight.dtype))


WideReadResult = tuple[torch.Tensor | None, torch.Tensor | QuantizedActivation]


class WideRead(NamedTuple):
    """A read+norm of the streams, and the linear it feeds if pre-quantized."""

    readout: WideResidualReadout
    norm: RMSNorm
    linear: nn.Module | None = None
    store_normed: bool = True


class WideResidualConnection(WideResidualReadout):
    """Reads a sublayer's input from the residual streams and writes its output."""

    def __init__(self, num_residuals: int, max_forget: float) -> None:
        super().__init__(num_residuals)
        self.max_forget = max_forget
        self.write_logit = nn.Parameter(torch.empty(num_residuals, dtype=torch.float32))
        self.retention_logit = nn.Parameter(
            torch.empty(num_residuals, dtype=torch.float32)
        )

    def write(self, hidden_states: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        shape = (1,) * (residuals.ndim - 2) + (self.num_residuals, 1)
        write = 2 * torch.sigmoid(self.write_logit.float())
        write = write.to(residuals.dtype).view(shape)
        retention = 1 - self.max_forget * torch.sigmoid(-self.retention_logit.float())
        retention = retention.to(residuals.dtype).view(shape)
        return torch.addcmul(
            residuals * retention,
            update.to(residuals.dtype).unsqueeze(-2),
            write,
        ).flatten(-2)

    def write_and_read(
        self,
        hidden_states: torch.Tensor,
        update: torch.Tensor,
        extra_update: torch.Tensor | None,
        reads: tuple[WideRead, ...],
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:
        return wide_reads(hidden_states, reads, (self, update, extra_update))


def wide_reads(
    streams: torch.Tensor,
    reads: tuple[WideRead, ...],
    write: tuple[WideResidualConnection, torch.Tensor, torch.Tensor | None]
    | None = None,
) -> tuple[torch.Tensor, tuple[WideReadResult, ...]]:
    """Optional write, then one or two read + RMSNorms of the streams.

    Runs as one Triton kernel for bf16/fp16 norms with up to two reads, otherwise as
    separate torch ops."""
    weight = reads[0].norm.weight
    if (
        len(reads) <= 2
        and not envs.VLLM_BATCH_INVARIANT
        and weight.dtype in (torch.bfloat16, torch.float16)
        and streams.dtype in (torch.float32, weight.dtype)
        and (write is None or streams.dtype in (torch.float32, write[1].dtype))
    ):
        connection, update, extra_update = write if write is not None else (None,) * 3
        second = reads[1] if len(reads) == 2 else None
        new_streams, out, out2 = (
            torch.ops.vllm.mistral_large5_xpu_fused_wide_write_read_rms_norm(
                streams,
                update,
                extra_update,
                connection.write_logit if connection is not None else None,
                connection.retention_logit if connection is not None else None,
                connection.max_forget if connection is not None else 0.0,
                reads[0].readout.read_logit,
                weight,
                reads[0].norm.variance_epsilon,
                second.readout.read_logit if second is not None else None,
                second.norm.weight if second is not None else None,
                second.norm.variance_epsilon if second is not None else 0.0,
            )
        )
        results = ((out, out),) + (((out2, out2),) if second is not None else ())
        return (new_streams if connection is not None else streams), results
    if write is not None:
        connection, update, extra_update = write
        if extra_update is not None:
            update = update + extra_update
        streams = connection.write(streams, update)
    normed = [read.readout.read_normed(streams, read.norm) for read in reads]
    return streams, tuple((x, x) for x in normed)
