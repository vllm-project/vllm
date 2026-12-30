# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""INT8-compressed tensor-parallel all-reduce over NCCL.

For GPUs whose TP all-reduce falls back to NCCL, e.g. PCIe GPUs without P2P
(custom all-reduce, symmetric memory and the FlashInfer IPC paths need P2P or
NVLink). There, large prefill all-reduces are bound by host-staged PCIe
bandwidth, so halving the bytes on the wire shortens prefill.

Two-shot scheme, as in ROCm QuickReduce INT8 and Flash Communication
(arXiv 2412.04964):

1. quantize the local tensor: symmetric INT8 per block of 32 values, one FP32
   scale per block, packed per destination rank;
2. all-to-all: rank r receives every rank's chunk r (reduce-scatter step);
3. dequantize, sum in FP32, requantize the reduced chunk;
4. all-gather the reduced chunks and dequantize.

Bytes per rank on the wire are (1 + 4/32) / 2 = 0.56 of a BF16 ring
all-reduce. Each (de)quantization is one fused Triton pass. The result is
lossy (about 1% relative RMS error per all-reduce, two quantizations), so it
is opt-in (VLLM_NCCL_QUANT_ALLREDUCE=INT8) and only used for eager BF16/FP16
tensors of at least VLLM_NCCL_QUANT_ALLREDUCE_MIN_SIZE_KB: decode steps (small,
CUDA-graph captured) keep the exact NCCL all-reduce. Every rank takes the same
branch because the decision depends only on the tensor size, dtype and the
capture state, which are identical across the TP group.
"""

import torch

import vllm.envs as envs
from vllm.triton_utils import tl, triton

BLOCK = 32  # values per scale
BLOCKS_PER_PROGRAM = 64

# Packed chunk layout (uint8): [C int8 values][C / BLOCK fp32 scales],
# i.e. P = C + C / BLOCK * 4 bytes per destination rank.


@triton.jit
def _round_clamp_int8(v):
    r = tl.where(v >= 0, tl.floor(v + 0.5), tl.ceil(v - 0.5))
    return tl.minimum(tl.maximum(r, -127.0), 127.0).to(tl.int8)


@triton.jit
def _quant_pack_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    n_valid,
    blocks_per_chunk,
    chunk_bytes,
    BLOCK: tl.constexpr,
    NB: tl.constexpr,
):
    b = tl.program_id(0) * NB + tl.arange(0, NB)
    chunk = b // blocks_per_chunk
    local_b = b - chunk * blocks_per_chunk
    cols = tl.arange(0, BLOCK)[None, :]
    elem = b[:, None] * BLOCK + cols
    x = tl.load(x_ptr + elem, mask=elem < n_valid, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-30) / 127.0
    q = _round_clamp_int8(x / scale[:, None])
    tl.store(q_ptr + chunk[:, None] * chunk_bytes + local_b[:, None] * BLOCK + cols, q)
    scale_off = (chunk * chunk_bytes + blocks_per_chunk * BLOCK) // 4 + local_b
    tl.store(s_ptr + scale_off, scale)


@triton.jit
def _sum_requant_kernel(
    q_in,
    s_in,
    q_out,
    s_out,
    world_size,
    blocks_per_chunk,
    chunk_bytes,
    BLOCK: tl.constexpr,
    NB: tl.constexpr,
):
    local_b = tl.program_id(0) * NB + tl.arange(0, NB)
    mask = local_b < blocks_per_chunk
    cols = tl.arange(0, BLOCK)[None, :]
    acc = tl.zeros((NB, BLOCK), dtype=tl.float32)
    for w in range(world_size):
        q = tl.load(
            q_in + w * chunk_bytes + local_b[:, None] * BLOCK + cols,
            mask=mask[:, None],
            other=0,
        ).to(tl.float32)
        scale_off = (w * chunk_bytes + blocks_per_chunk * BLOCK) // 4 + local_b
        acc += q * tl.load(s_in + scale_off, mask=mask, other=0.0)[:, None]
    scale = tl.maximum(tl.max(tl.abs(acc), axis=1), 1e-30) / 127.0
    q = _round_clamp_int8(acc / scale[:, None])
    tl.store(q_out + local_b[:, None] * BLOCK + cols, q, mask=mask[:, None])
    tl.store(s_out + (blocks_per_chunk * BLOCK) // 4 + local_b, scale, mask=mask)


@triton.jit
def _dequant_unpack_kernel(
    q_ptr,
    s_ptr,
    y_ptr,
    n_valid,
    blocks_per_chunk,
    chunk_bytes,
    BLOCK: tl.constexpr,
    NB: tl.constexpr,
):
    b = tl.program_id(0) * NB + tl.arange(0, NB)
    chunk = b // blocks_per_chunk
    local_b = b - chunk * blocks_per_chunk
    cols = tl.arange(0, BLOCK)[None, :]
    elem = b[:, None] * BLOCK + cols
    mask = elem < n_valid
    q = tl.load(
        q_ptr + chunk[:, None] * chunk_bytes + local_b[:, None] * BLOCK + cols,
        mask=mask,
        other=0,
    ).to(tl.float32)
    scale = tl.load(
        s_ptr + (chunk * chunk_bytes + blocks_per_chunk * BLOCK) // 4 + local_b
    )
    tl.store(y_ptr + elem, (q * scale[:, None]).to(y_ptr.dtype.element_ty), mask=mask)


def packed_layout(numel: int, world_size: int) -> tuple[int, int]:
    """(blocks per rank chunk, bytes per packed rank chunk) for `numel` values."""
    unit = world_size * BLOCK * BLOCKS_PER_PROGRAM
    blocks_per_chunk = (numel + unit - 1) // unit * BLOCKS_PER_PROGRAM
    return blocks_per_chunk, blocks_per_chunk * (BLOCK + 4)


def quant_pack(x: torch.Tensor, world_size: int) -> torch.Tensor:
    """Flat BF16/FP16 tensor -> uint8 [world_size, chunk_bytes], one packed
    INT8 chunk per destination rank (zero padded)."""
    n = x.numel()
    blocks_per_chunk, chunk_bytes = packed_layout(n, world_size)
    out = torch.empty((world_size, chunk_bytes), dtype=torch.uint8, device=x.device)
    grid = (world_size * blocks_per_chunk // BLOCKS_PER_PROGRAM,)
    _quant_pack_kernel[grid](
        x,
        out.view(torch.int8),
        out.view(torch.float32),
        n,
        blocks_per_chunk,
        chunk_bytes,
        BLOCK=BLOCK,
        NB=BLOCKS_PER_PROGRAM,
    )
    return out


def sum_requant(packed: torch.Tensor, blocks_per_chunk: int) -> torch.Tensor:
    """uint8 [W, chunk_bytes] (W packed copies of one chunk) -> uint8
    [1, chunk_bytes] holding their FP32 sum, requantized."""
    world_size, chunk_bytes = packed.shape
    out = torch.empty((1, chunk_bytes), dtype=torch.uint8, device=packed.device)
    _sum_requant_kernel[(blocks_per_chunk // BLOCKS_PER_PROGRAM,)](
        packed.view(torch.int8),
        packed.view(torch.float32),
        out.view(torch.int8),
        out.view(torch.float32),
        world_size,
        blocks_per_chunk,
        chunk_bytes,
        BLOCK=BLOCK,
        NB=BLOCKS_PER_PROGRAM,
    )
    return out


def dequant_unpack(
    packed: torch.Tensor, numel: int, dtype: torch.dtype
) -> torch.Tensor:
    """uint8 [W, chunk_bytes] -> flat tensor of `numel` values in `dtype`."""
    world_size, chunk_bytes = packed.shape
    blocks_per_chunk = chunk_bytes // (BLOCK + 4)
    out = torch.empty(numel, dtype=dtype, device=packed.device)
    grid = (world_size * blocks_per_chunk // BLOCKS_PER_PROGRAM,)
    _dequant_unpack_kernel[grid](
        packed.view(torch.int8),
        packed.view(torch.float32),
        out,
        numel,
        blocks_per_chunk,
        chunk_bytes,
        BLOCK=BLOCK,
        NB=BLOCKS_PER_PROGRAM,
    )
    return out


def should_use_nccl_quant_all_reduce(inp: torch.Tensor) -> bool:
    return (
        envs.VLLM_NCCL_QUANT_ALLREDUCE == "INT8"
        and inp.dtype in (torch.bfloat16, torch.float16)
        and inp.numel() * inp.element_size()
        >= envs.VLLM_NCCL_QUANT_ALLREDUCE_MIN_SIZE_KB * 1024
        and not torch.cuda.is_current_stream_capturing()
    )


def nccl_quant_all_reduce(inp: torch.Tensor, pynccl_comm) -> torch.Tensor:
    """INT8-compressed all-reduce of `inp` over `pynccl_comm` (out of place)."""
    world_size = pynccl_comm.world_size
    x = inp.contiguous().view(-1)
    n = x.numel()
    blocks_per_chunk, _ = packed_layout(n, world_size)
    send = quant_pack(x, world_size)
    recv = torch.empty_like(send)
    ones = [1] * world_size
    pynccl_comm.all_to_all_single(recv, send, ones, ones)
    mine = sum_requant(recv, blocks_per_chunk)
    gathered = torch.empty_like(send)
    pynccl_comm.all_gather(gathered, mine)
    return dequant_unpack(gathered, n, inp.dtype).view(inp.shape)
