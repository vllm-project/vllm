# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused top-8 routing from Ergo's FP32 gate logits."""

from functools import cache

import torch

from vllm.triton_utils import tl, triton

FLAT_ROUTER_NUM_EXPERTS = 256
FLAT_ROUTER_MAX_ROWS = 384
TOPK = 8


@triton.jit(do_not_specialize_on_alignment=["Padding"])
def _gate_top8(
    Logits,
    Bias,
    Padding,
    RouteWeights,
    RouteIds,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    SCALING: tl.constexpr,
):
    row = tl.program_id(0)
    topk_slots = tl.arange(0, TOPK)
    skip = False
    if HAS_PADDING:
        skip = tl.load(Padding + row)
    if skip:
        tl.store(RouteWeights + row * TOPK + topk_slots, 0.0)
        tl.store(RouteIds + row * TOPK + topk_slots, -1)
    else:
        expert_ids = tl.arange(0, E)
        logits = tl.load(Logits + row * E + expert_ids)
        scores = 1.0 / (1.0 + tl.exp2(logits * -1.4426950408889634))
        scores = tl.where(scores == scores, scores, 0.0)  # noqa: PLR0124
        biased = scores + tl.load(Bias + expert_ids)
        # AITER's pinned float4 wave64 router has an explicit legacy tie order.
        lane = expert_ids >> 2
        low2 = (lane & 3) ^ tl.where((lane & 4) != 0, 3, 0)
        bit2 = (((lane >> 2) ^ (lane >> 3)) & 1) << 2
        lane_priority = ((~lane) & 0x38) | bit2 | low2
        expert_priority = (lane_priority << 10) | ((expert_ids & 3) << 8)
        expert_key = expert_priority | expert_ids
        selected = tl.full((TOPK,), 0, tl.int32)
        for position in tl.static_range(TOPK):
            best = tl.max(biased, axis=0)
            key = tl.min(tl.where(biased == best, expert_key, 1 << 16), axis=0)
            expert = key & (E - 1)
            selected = tl.where(topk_slots == position, expert, selected)
            biased = tl.where(expert_ids == expert, float("-inf"), biased)

        weights = tl.gather(scores, selected, axis=0)
        weights = weights / tl.maximum(tl.sum(weights, axis=0), 1.0e-20)
        tl.store(RouteWeights + row * TOPK + topk_slots, weights * SCALING)
        tl.store(RouteIds + row * TOPK + topk_slots, selected)


def flat_routes_from_logits(
    logits: torch.Tensor,
    correction_bias: torch.Tensor,
    scale: float,
    padding: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = logits.shape[0]
    weights = torch.empty((rows, TOPK), device=logits.device, dtype=torch.float32)
    ids = torch.empty((rows, TOPK), device=logits.device, dtype=torch.int32)
    _gate_top8[(rows,)](
        logits,
        correction_bias,
        correction_bias if padding is None else padding,
        weights,
        ids,
        FLAT_ROUTER_NUM_EXPERTS,
        TOPK,
        padding is not None,
        scale,
        num_warps=1,
    )
    return weights, ids


@cache
def warm_up_flat_router(device: torch.device, scale: float) -> None:
    """Compile both padding variants before graph capture."""
    logits = torch.zeros(
        (1, FLAT_ROUTER_NUM_EXPERTS), device=device, dtype=torch.float32
    )
    bias = torch.zeros(FLAT_ROUTER_NUM_EXPERTS, device=device, dtype=torch.float32)
    padding = torch.zeros(1, device=device, dtype=torch.bool)
    flat_routes_from_logits(logits, bias, scale, None)
    flat_routes_from_logits(logits, bias, scale, padding)
