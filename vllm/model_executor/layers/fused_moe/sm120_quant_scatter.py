# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantize and permute an ordinary SM120 MXFP4 MoE input in one pass."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _quantize_token(values, K: tl.constexpr):
    shifts = tl.arange(0, 4) * 8
    grouped = tl.reshape(values.to(tl.float32), (K // 128, 128))
    peak = tl.maximum(tl.max(tl.abs(grouped), 1), 1.0e-10)
    raw = tl.maximum(tl.div_rn(peak, 448.0), 1.0e-10)
    bits = raw.to(tl.uint32, bitcast=True)
    exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    quant = grouped * tl.div_rn(1.0, scale)[:, None]
    quant = tl.reshape(tl.clamp(quant, -448.0, 448.0), (K,)).to(tl.float8e4nv)
    packed = tl.sum(tl.reshape(exponent, (K // 512, 4)) << shifts[None, :], axis=1)
    return quant, packed


@triton.jit
def _tiny_scatter(
    x,
    ids,
    out,
    scale_out,
    layout,
    inv,
    NUM_EXPERTS: tl.constexpr,
    SLOTS: tl.constexpr,
    WIDTH: tl.constexpr,
    ALIGN: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
):
    j = tl.program_id(0)
    lane = tl.arange(0, WIDTH)
    expert_ids = tl.load(ids + lane, mask=lane < SLOTS, other=NUM_EXPERTS).to(tl.int32)
    sorted_ids = tl.sort(expert_ids, descending=False)
    prev = tl.gather(sorted_ids, tl.maximum(lane - 1, 0), axis=0)
    first = (
        ((lane == 0) | (sorted_ids != prev))
        & (sorted_ids < NUM_EXPERTS)
        & (sorted_ids >= 0)
    )
    unique_rank = tl.cumsum(first.to(tl.int32), 0) - 1

    # Every CTA initializes one physical tile, including unused tail tiles.
    owner = tl.max(tl.where(first & (unique_rank == j), sorted_ids, -1), 0)
    count = tl.sum(((expert_ids == owner) & (owner >= 0)).to(tl.int32), 0)
    offset = tl.arange(0, ALIGN)
    tl.store(layout + j * ALIGN + offset, tl.where(offset < count, owner, -1))

    expert = tl.load(ids + j)
    if (expert >= 0) & (expert < NUM_EXPERTS):
        preceding = tl.sum((first & (sorted_ids < expert)).to(tl.int32), 0)
        within = tl.sum(((expert_ids == expert) & (lane < j)).to(tl.int32), 0)
        row = preceding * ALIGN + within
        tl.store(inv + j, row)
        BLOCK_K: tl.constexpr = triton.next_power_of_2(K)
        channels = tl.arange(0, BLOCK_K)
        packs = tl.arange(0, BLOCK_K // 512)
        values = tl.load(x + (j // TOPK) * K + channels, mask=channels < K, other=0)
        quant, packed = _quantize_token(values, BLOCK_K)
        tl.store(out + row * K + channels, quant, mask=channels < K)
        tl.store(
            scale_out + packs * SCALE_STRIDE + row,
            packed.to(tl.int32, bitcast=True),
            mask=packs < K // 512,
        )


def is_tiny_scatter_layout(
    tokens: int, slots: int, capacity: int, alignment: int
) -> bool:
    return 0 < tokens <= 16 and alignment >= slots and capacity == slots * alignment


def quantize_and_scatter(
    x: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    num_experts: int,
    alignment: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Write FP8 inputs and packed UE8M0 scales directly to routed rows."""
    m, k = x.shape
    assert k % 512 == 0, "packed UE8M0 scales require K divisible by 512"
    capacity = out.size(0)
    slots = ids.numel()
    assert is_tiny_scatter_layout(m, slots, capacity, alignment)
    layout = torch.empty(capacity, dtype=torch.int32, device=x.device)
    inv = torch.empty_like(ids, dtype=torch.int32)
    scale_stride = triton.cdiv(capacity, 4) * 4
    scales = torch.empty_strided(
        (capacity, k // 512), (1, scale_stride), dtype=torch.int32, device=x.device
    )
    # Each distinct expert fits one tile. Rank its ID for the tile, then
    # count earlier matching slots for the row within that tile.
    _tiny_scatter[(slots,)](
        x,
        ids,
        out,
        scales,
        layout,
        inv,
        NUM_EXPERTS=num_experts,
        SLOTS=slots,
        WIDTH=triton.next_power_of_2(slots),
        ALIGN=alignment,
        K=k,
        TOPK=ids.size(1),
        SCALE_STRIDE=scale_stride,
        num_warps=4,
    )
    return scales, layout, inv
