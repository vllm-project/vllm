# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused top-8 routing from Ergo's FP32 gate logits."""

import torch

from vllm.triton_utils import tl, triton

EXPERTS = 256
TOPK = 8
MAX_ROWS = 384


@triton.jit
def _gate_top8(
    Partials,
    Bias,
    Padding,
    RouteWeights,
    RouteIds,
    M: tl.constexpr,
    E: tl.constexpr,
    SPLITS: tl.constexpr,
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
        split_ids = tl.arange(0, SPLITS)
        p = tl.load(Partials + (split_ids[:, None] * M + row) * E + expert_ids[None, :])
        logits = tl.sum(p, axis=0)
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


def _finish_routes(
    partial: torch.Tensor,
    rows: int,
    splits: int,
    correction_bias: torch.Tensor,
    scale: float,
    padding: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    weights = torch.empty((rows, TOPK), device=partial.device, dtype=torch.float32)
    ids = torch.empty((rows, TOPK), device=partial.device, dtype=torch.int32)
    _gate_top8[(rows,)](
        partial,
        correction_bias,
        correction_bias if padding is None else padding,
        weights,
        ids,
        rows,
        EXPERTS,
        splits,
        TOPK,
        padding is not None,
        scale,
        num_warps=1,
    )
    return weights, ids


def flat_routes_from_logits(
    logits: torch.Tensor,
    correction_bias: torch.Tensor,
    scale: float,
    padding: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _finish_routes(logits, logits.shape[0], 1, correction_bias, scale, padding)
