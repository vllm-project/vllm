# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare MoonEP prefetch selectors on the same fixed allocation [R, E].

    python benchmarks/kernels/benchmark_moonep_planning.py --tokens 1024
    python benchmarks/kernels/benchmark_moonep_planning.py --blocks 8 32

Save the planner's post-balancing int32 [destination, expert] counts with
torch.save(alloc.cpu(), "alloc.pt") and pass --alloc alloc.pt. The synthetic
default pairs ranks so each destination has at most one remote owner.

Repeated argmax (MoonEP 7745ffa) and parallel ranking (vllm-ascend #26722)
use B slots and retain overflow in the original E groups. Compaction
(MoonEP 33327eb) takes all remote experts in ID order with E/R slots.
Compare timings with care when the budgets or output layouts differ.
Times include output allocation, excluding planning inputs and communication.
Only ranking varies its CPU chunk size or Triton programs per destination.
Auto uses 8 through 8192 routes per rank and 32 above. Pass --blocks to
time fixed widths on the same allocation. Each JSON line reports one run.
Compaction is skipped if any destination needs more than E/R remote slots.
"""

import argparse
import json
import time
from functools import partial
from importlib import import_module

import torch


def _check_blocks(blocks: int) -> int:
    if not 8 <= blocks <= 56:
        raise ValueError("blocks must be in [8,56]")
    return blocks


def planning_blocks(routes: int, default: int = 32, override: int | None = None) -> int:
    """Choose a width using the per-rank route count S*K."""
    blocks = 8 if routes <= 8192 else max(8, min(default, 32))
    return _check_blocks(blocks if override is None else override)


def load_allocation(path: str) -> tuple[torch.Tensor, int]:
    """Read a fixed-capacity allocation in destination-major order."""
    counts = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(counts, torch.Tensor)
        or counts.ndim != 2
        or counts.numel() == 0
        or counts.dtype != torch.int32
        or counts.layout != torch.strided
        or counts.shape[1] % counts.shape[0]
        or (counts < 0).any()
    ):
        raise ValueError("Expected nonnegative int32 [R, E] counts with E % R == 0")
    totals = counts.sum(1)
    if totals[0] == 0 or (totals != totals[0]).any():
        raise ValueError("Expected equal positive route totals per destination")
    return counts.contiguous(), int(totals[0])


def _outputs(counts: torch.Tensor, slots: int, compact: bool = False):
    ranks, experts = counts.shape
    if not ranks or not experts or experts % ranks or slots < 1:
        raise ValueError("Expected divisible expert placement and positive slots")
    if counts.dtype != torch.int32 or not counts.is_contiguous():
        raise ValueError("Expected contiguous int32 counts")
    if compact:
        # Each row holds its own local experts followed by the remote slots.
        counts = counts.view(ranks, ranks, -1).diagonal().T
    return counts.new_full((ranks, slots), -1), torch.nn.functional.pad(
        counts, (0, slots)
    )


def sorted_reference(counts: torch.Tensor, slots: int, *, compact: bool = False):
    """Scalar oracle for the two different output layouts."""
    ranks, experts = counts.shape
    local = experts // ranks
    prefix = local if compact else experts
    selected = counts.new_full((ranks, slots), -1)
    groups = counts.new_zeros((ranks, prefix + slots))
    for dest, row in enumerate(counts.tolist()):
        start = dest * local if compact else 0
        groups[dest, :prefix] = counts[dest, start : start + prefix]
        remote = [(n, e) for e, n in enumerate(row) if n > 0 and e // local != dest]
        if not compact:
            remote.sort(reverse=True)
        elif len(remote) > slots:
            raise ValueError("Too many remote experts for compact layout")
        for slot, (n, e) in enumerate(remote[:slots]):
            selected[dest, slot] = e
            groups[dest, prefix + slot] = n
            if not compact:
                groups[dest, e] = 0
    return selected, groups


def _remote_mask(counts: torch.Tensor) -> torch.Tensor:
    ranks, experts = counts.shape
    owners = torch.arange(experts, device=counts.device) // (experts // ranks)
    dests = torch.arange(ranks, device=counts.device)
    return (owners != dests[:, None]) & (counts > 0)


def argmax_candidates(counts: torch.Tensor, slots: int):
    """Pick one maximum per round, resolving ties in favor of the larger ID."""
    selected, groups = _outputs(counts, slots)
    experts = counts.size(1)
    remaining = torch.where(_remote_mask(counts), counts, 0).flip(1)
    for slot in range(slots):
        values, index = remaining.max(dim=1)
        (dest,) = torch.where(values > 0)
        expert = experts - 1 - index[dest]
        selected[dest, slot] = expert.int()
        groups[dest, experts + slot] = values[dest]
        groups[dest, expert] = 0
        remaining[dest, index[dest]] = 0
    return selected, groups


def compact_candidates(counts: torch.Tensor):
    """Pack positive remote groups by ascending ID without a top-B cutoff."""
    local = counts.size(1) // counts.size(0)
    selected, groups = _outputs(counts, local, compact=True)
    remote = _remote_mask(counts)
    positions = remote.cumsum(dim=1)
    if (positions[:, -1] > local).any():
        raise ValueError("Too many remote experts for compact layout")
    dest, expert = torch.where(remote)
    slot = positions[dest, expert] - 1
    selected[dest, slot] = expert.int()
    groups[dest, local + slot] = counts[dest, expert]
    return selected, groups


def rank_candidates(counts: torch.Tensor, slots: int, blocks: int):
    """Compare candidates in batches without clearing the input being read."""
    _check_blocks(blocks)
    selected, groups = _outputs(counts, slots)
    experts = counts.size(1)
    ids = torch.arange(experts, device=counts.device)
    remote = _remote_mask(counts)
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


def triton_candidates(counts: torch.Tensor, slots: int, blocks: int, method="rank"):
    """Launch after checking the compact capacity against the CPU allocation."""
    ranks, experts = counts.shape
    if method == "rank":
        _check_blocks(blocks)
    elif method not in ("argmax", "compact") or blocks != 1:
        raise ValueError("Argmax and compact require one program per row")
    if method == "compact" and slots != experts // ranks:
        raise ValueError("Compact requires E/R slots")
    selected, groups = _outputs(counts, slots, compact=method == "compact")
    # Keep Triton optional for CPU runs, both as a script and a package.
    prefix = f"{__package__}." if __package__ else ""
    kernel = import_module(prefix + "moonep_planning_triton").select_kernel
    kernel[(blocks, ranks)](
        counts,
        selected,
        groups,
        experts,
        experts // ranks,
        slots,
        1 << (experts - 1).bit_length(),
        method,
    )
    return selected, groups


def _measure(run, expected, counts, iters):
    # Compile and validate outside the timed loop.
    actual = run()
    torch.testing.assert_close(tuple(t.cpu() for t in actual), expected)
    if counts.is_cuda:
        torch.accelerator.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        run()
    if counts.is_cuda:
        torch.accelerator.synchronize()
    return (time.perf_counter() - start) * 1e6 / iters


def _synthetic_counts(ranks: int, experts: int, routes: int):
    # Even destinations hold local work. Odd destinations help their neighbor.
    local = experts // ranks
    owner = torch.arange(ranks) // 2 * 2
    rng = torch.Generator().manual_seed(7)
    ids = torch.randint(local, (ranks, routes), generator=rng)
    ids += owner[:, None] * local
    counts = torch.zeros(ranks, experts, dtype=torch.int32)
    return counts.scatter_add_(1, ids, torch.ones_like(ids, dtype=torch.int32))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--alloc", help="Saved fixed-capacity allocation tensor")
    parser.add_argument("--ranks", type=int, help="Synthetic EP size (default 4)")
    parser.add_argument("--experts", type=int, help="Global expert count (default 128)")
    parser.add_argument("--tokens", type=int, help="Capacity per rank (default 1024)")
    parser.add_argument("--topk", type=int, help="Routes per token (default 8)")
    parser.add_argument("--slots", type=int, default=4, help="Argmax and rank budget")
    parser.add_argument(
        "--blocks",
        type=int,
        nargs="+",
        help="Compare ranking widths on the same input (default auto, 8 or 32)",
    )
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    dims = (args.ranks, args.experts, args.tokens, args.topk)
    if args.iters <= 0 or args.slots <= 0:
        parser.error("Positive slots and iterations required")
    if args.alloc is not None:
        if any(d is not None for d in dims):
            parser.error("--alloc cannot be combined with synthetic dimensions")
        counts, routes = load_allocation(args.alloc)
    else:
        if any(d is not None and d <= 0 for d in dims):
            parser.error("Positive dimensions required")
        ranks, experts = args.ranks or 4, args.experts or 128
        if experts % ranks:
            parser.error("Expected experts divisible by ranks")
        routes = (args.tokens or 1024) * (args.topk or 8)
        counts = _synthetic_counts(ranks, experts, routes)

    ranks, experts = counts.shape
    local = experts // ranks
    auto = planning_blocks(routes)
    widths = [_check_blocks(w) for w in dict.fromkeys(args.blocks or [auto])]
    candidates = _remote_mask(counts).sum(1)
    common = dict(
        workload="allocation" if args.alloc is not None else "synthetic",
        device=args.device,
        ranks=ranks,
        experts=experts,
        routes_per_rank=routes,
        remote_experts_per_rank=candidates.tolist(),
        auto_blocks=auto,
    )
    data = counts.to(args.device, copy=True)
    bounded = sorted_reference(counts, args.slots)
    runs = [("argmax", None), *(("rank", w) for w in widths), ("compact", None)]
    for name, width in runs:
        compact = name == "compact"
        slots = local if compact else args.slots
        overflow = int((candidates > slots).sum())
        row = dict(
            common, selector=name, slots=slots, blocks=width, over_budget_ranks=overflow
        )
        if compact and overflow:
            # A dense allocation may violate the single-remote-owner bound.
            print(json.dumps(dict(row, skipped="remote experts exceed E/R")))
            continue
        expected = sorted_reference(counts, local, compact=True) if compact else bounded
        if data.is_cuda:
            run = partial(triton_candidates, data, slots, width or 1, name)
        elif compact:
            run = partial(compact_candidates, data)
        elif width is not None:
            run = partial(rank_candidates, data, slots, width)
        else:
            run = partial(argmax_candidates, data, slots)
        elapsed = _measure(run, expected, data, args.iters)
        torch.testing.assert_close(data.cpu(), counts)
        print(json.dumps(dict(row, verified=True, mean_us=round(elapsed, 2))))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
