# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EPLB ``load_metric="blocks"``: weight passes per expert and per die bin.

A MegaMoE decode rank streams one weight pass per ``block_tokens``-token block of
each local expert it received tokens for, on the die that homes the expert's slot
(local slots split into ``packs`` equal die halves). The lockstep step pays the
busiest die. The load the policy balances is therefore, per logical expert, the
sum over recorded steps of ``ceil(c / block_tokens)``, where ``c`` is that step's
route count summed over the EP group (not the routes summed over the window).

All functions take the EP-summed per-step window ``steps`` ``[W, L, E]`` (route
counts per logical expert, any integer dtype, on device) and work in step chunks
so no temporary is larger than ``chunk x L x E`` int64.
"""

from __future__ import annotations

import torch

_CHUNK = 32


def window_blocks(
    steps: torch.Tensor, block_tokens: int, chunk: int = _CHUNK
) -> torch.Tensor:
    """Sum over steps of ``ceil(c / block_tokens)``: ``[L, E]`` int64."""
    w, layers, experts = steps.shape
    out = torch.zeros(layers, experts, dtype=torch.int64, device=steps.device)
    for s in range(0, w, chunk):
        c = steps[s : s + chunk].to(torch.int64)
        out += torch.div(
            c + (block_tokens - 1), block_tokens, rounding_mode="floor"
        ).sum(0)
    return out


def bin_of_logical(
    physical_to_logical: torch.Tensor, num_bins: int
) -> torch.Tensor | None:
    """``[L, E]`` bin (die or rank) of each logical expert for a replica-free map
    (``physical_to_logical`` ``[L, P]`` with ``P == E``, each logical id once per
    layer); ``None`` when the map has replicas or holes."""
    layers, phys = physical_to_logical.shape
    if phys % num_bins:
        return None
    p2l = physical_to_logical.to(torch.int64)
    if bool((p2l < 0).any()):
        return None
    slot_bin = (torch.arange(phys, device=p2l.device) // (phys // num_bins)).expand(
        layers, phys
    )
    out = torch.full((layers, phys), -1, dtype=torch.int64, device=p2l.device)
    out.scatter_(1, p2l, slot_bin)
    if bool((out < 0).any()):
        return None
    return out


@torch.no_grad()
def die_pass_score(
    steps: torch.Tensor,
    physical_to_logical: torch.Tensor,
    num_ranks: int,
    packs: int,
    block_tokens: int,
    chunk: int = _CHUNK,
) -> dict[str, float] | None:
    """Mean over (non-empty step, layer) of the busiest die's weight passes
    (``die_max``), the busiest rank's passes (``rank_max``), and the mean die
    (``die_mean``) under a placement; ``None`` for maps with replicas."""
    bins = num_ranks * packs
    die = bin_of_logical(physical_to_logical, bins)
    if die is None:
        return None
    w, layers, experts = steps.shape
    if die.shape[1] != experts:
        return None
    dev = steps.device
    s_die = torch.zeros((), dtype=torch.float64, device=dev)
    s_rank = torch.zeros((), dtype=torch.float64, device=dev)
    s_mean = torch.zeros((), dtype=torch.float64, device=dev)
    n = torch.zeros((), dtype=torch.float64, device=dev)
    for s in range(0, w, chunk):
        c = steps[s : s + chunk].to(torch.int64)
        k = c.shape[0]
        blk = torch.div(c + (block_tokens - 1), block_tokens, rounding_mode="floor")
        per_die = torch.zeros(k, layers, bins, dtype=torch.int64, device=dev)
        per_die.scatter_add_(2, die.unsqueeze(0).expand(k, layers, experts), blk)
        live = (per_die.sum(-1) > 0).to(torch.float64)
        s_die += (per_die.amax(-1).to(torch.float64) * live).sum()
        s_rank += (
            per_die.view(k, layers, num_ranks, packs).sum(-1).amax(-1).to(torch.float64)
            * live
        ).sum()
        s_mean += (per_die.to(torch.float64).mean(-1) * live).sum()
        n += live.sum()
    denom = max(float(n.item()), 1.0)
    return {
        "die_max": float(s_die.item()) / denom,
        "rank_max": float(s_rank.item()) / denom,
        "die_mean": float(s_mean.item()) / denom,
        "live_layer_steps": float(n.item()),
    }


def linear_map(layers: int, phys: int, device: torch.device) -> torch.Tensor:
    return torch.arange(phys, device=device, dtype=torch.int64).expand(layers, phys)


def split_dies(
    physical_to_logical: torch.Tensor,
    weight: torch.Tensor,
    num_ranks: int,
    packs: int,
) -> torch.Tensor:
    """``die_split="rank_then_die"``, stage 2: keep each rank's expert set from a
    rank-level placement and re-split every rank's local slots into ``packs`` equal
    die halves by an LPT of ``weight`` (``[L, E]`` weight passes per logical
    expert; a replicated expert's passes split evenly over its replicas). Experts
    that stay in their die keep their slot order where possible (local copies
    only). Returns the new ``[L, P]`` map (same dtype); identity when packs <= 1."""
    if packs <= 1:
        return physical_to_logical
    p2l = physical_to_logical.cpu().to(torch.int64)
    w = weight.cpu().to(torch.float64)
    layers, phys = p2l.shape
    spr = phys // num_ranks
    per = spr // packs
    assert spr * num_ranks == phys and per * packs == spr
    out = p2l.clone()
    for layer in range(layers):
        row = p2l[layer]
        valid = row >= 0
        reps = torch.bincount(row[valid], minlength=w.shape[1]).to(torch.float64)
        slot_w = torch.zeros(phys, dtype=torch.float64)
        slot_w[valid] = w[layer, row[valid]] / reps[row[valid]]
        for r in range(num_ranks):
            base = r * spr
            sw = slot_w[base : base + spr].tolist()
            # LPT: heaviest first into the lightest non-full die; ties -> the die
            # the slot already sits in (fewer moves), then the lower die index.
            order = sorted(range(spr), key=lambda i: (-sw[i], i))
            load = [0.0] * packs
            bins: list[list[int]] = [[] for _ in range(packs)]
            for i in order:
                cur = i // per
                best = min(
                    (d for d in range(packs) if len(bins[d]) < per),
                    key=lambda d: (load[d], d != cur, d),
                )
                bins[best].append(i)
                load[best] += sw[i]
            for d in range(packs):
                # slots already in die d stay put; the rest fill d's free slots
                stay = sorted(i for i in bins[d] if i // per == d)
                move = sorted(i for i in bins[d] if i // per != d)
                free = [j for j in range(d * per, (d + 1) * per) if j not in set(stay)]
                for i in stay:
                    out[layer, base + i] = row[base + i]
                for j, i in zip(free, move):
                    out[layer, base + j] = row[base + i]
    return out.to(physical_to_logical.dtype)
