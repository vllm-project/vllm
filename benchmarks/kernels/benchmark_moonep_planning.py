# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experiment with MoonEP prefetch selection on a fixed allocation [R, E].

Run: python benchmarks/kernels/benchmark_moonep_planning.py --tokens 1024
Use --device cuda for a standalone Triton selector. This measures selection,
including output allocation, not the full MoonEP planner or communication.
The candidate ranking and block heuristic follow vllm-ascend PR #26722.
Blocks count programs per destination, not reserved physical SMs. Neither
path changes the installed MoonEP SDK.
"""

import argparse
import json
import time
from functools import lru_cache

import torch


def planning_blocks(routes: int, default: int = 32, override: int | None = None) -> int:
    """Choose a width using the per-rank route count S*K."""
    blocks = 8 if routes <= 8192 else max(8, min(default, 32))
    if override is not None:
        blocks = override
    if not 8 <= blocks <= 56:
        raise ValueError("blocks must be in [8,56]")
    return blocks


def _outputs(counts: torch.Tensor, slots: int) -> tuple[torch.Tensor, torch.Tensor]:
    ranks, experts = counts.shape
    if not ranks or not experts or experts % ranks or slots < 1:
        raise ValueError("Expected divisible expert placement and positive slots")
    if counts.dtype != torch.int32 or not counts.is_contiguous():
        raise ValueError("Expected contiguous int32 counts")
    return counts.new_full((ranks, slots), -1), torch.nn.functional.pad(
        counts, (0, slots)
    )


def sorted_reference(counts: torch.Tensor, slots: int):
    """Sequential CPU oracle, ordered by decreasing count then global ID."""
    selected, groups = _outputs(counts, slots)
    ranks, experts = counts.shape
    for dest, row in enumerate(counts.tolist()):
        remote = [
            (n, e)
            for e, n in enumerate(row)
            if n > 0 and e // (experts // ranks) != dest
        ]
        for slot, (n, e) in enumerate(sorted(remote, reverse=True)[:slots]):
            selected[dest, slot] = e
            groups[dest, experts + slot] = n
            groups[dest, e] = 0
    return selected, groups


def rank_candidates(counts: torch.Tensor, slots: int, blocks: int):
    """Compare candidates in batches without clearing the input being read."""
    selected, groups = _outputs(counts, slots)
    ranks, experts = counts.shape
    ids = torch.arange(experts, device=counts.device)
    dests = torch.arange(ranks, device=counts.device)
    remote = (ids // (experts // ranks) != dests[:, None]) & (counts > 0)
    others = counts[:, None, :]
    for start in range(0, experts, blocks):
        part = slice(start, start + blocks)
        candidate = counts[:, part, None]
        ahead = (others > candidate) | ((others == candidate) & (ids > ids[part, None]))
        position = (ahead & remote[:, None, :]).sum(-1)
        d, i = torch.where(remote[:, part] & (position < slots))
        slot = position[d, i]
        e = i + start
        selected[d, slot] = e.int()
        groups[d, experts + slot] = counts[d, e]
        groups[d, e] = 0
    return selected, groups


@lru_cache(maxsize=1)
def _triton_kernel():
    from vllm.triton_utils import tl, triton

    @triton.jit
    def select(
        counts,
        selected,
        groups,
        E: tl.constexpr,
        LOCAL: tl.constexpr,
        B: tl.constexpr,
        TILE: tl.constexpr,
    ):
        d = tl.program_id(1)
        ids = tl.arange(0, TILE)
        others = tl.load(counts + d * E + ids, mask=ids < E, other=0)
        remote = (ids // LOCAL != d) & (others > 0)
        for e in range(tl.program_id(0), E, tl.num_programs(0)):
            n = tl.load(counts + d * E + e)
            ahead = (others > n) | ((others == n) & (ids > e))
            slot = tl.sum((remote & ahead).to(tl.int32), 0)
            take = (n > 0) & (e // LOCAL != d) & (slot < B)
            # IDs break every tie. Each write has a unique destination.
            tl.store(selected + d * B + slot, e, mask=take)
            tl.store(groups + d * (E + B) + E + slot, n, mask=take)
            tl.store(groups + d * (E + B) + e, 0, mask=take)

    return select


def triton_candidates(counts: torch.Tensor, slots: int, blocks: int):
    """Run the experimental GPU selector, with immutable allocation counts."""
    selected, groups = _outputs(counts, slots)
    ranks, experts = counts.shape
    _triton_kernel()[(blocks, ranks)](
        counts,
        selected,
        groups,
        experts,
        experts // ranks,
        slots,
        1 << (experts - 1).bit_length(),
    )
    return selected, groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    if min(args.ranks, args.experts, args.tokens, args.topk, args.iters) <= 0:
        parser.error("Positive dimensions and iterations required")

    routes = args.tokens * args.topk
    blocks = planning_blocks(routes, override=args.blocks)
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(args.experts, (args.ranks, routes), generator=g)
    counts = torch.zeros(args.ranks, args.experts, dtype=torch.int32)
    counts.scatter_add_(1, ids, torch.ones_like(ids, dtype=torch.int32))
    expected = sorted_reference(counts, args.slots)
    data = counts.to(args.device)
    run = triton_candidates if data.is_cuda else rank_candidates
    actual = run(data, args.slots, blocks)
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result.cpu(), reference, rtol=0, atol=0)

    if data.is_cuda:
        torch.accelerator.synchronize()
    start = time.perf_counter()
    for _ in range(args.iters):
        run(data, args.slots, blocks)
    if data.is_cuda:
        torch.accelerator.synchronize()
    elapsed = (time.perf_counter() - start) * 1e6 / args.iters
    print(
        json.dumps(
            dict(
                selector=run.__name__,
                routes_per_rank=routes,
                blocks=blocks,
                verified=True,
                mean_us=round(elapsed, 2),
            )
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
