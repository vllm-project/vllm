# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay MoonEP source deduplication on CPU with a fixed dispatch plan.

    python benchmarks/kernels/benchmark_moonep_source_dedup.py --tokens 32,8,0,5
    python benchmarks/kernels/benchmark_moonep_source_dedup.py --plan plan.pt

For each source token and destination rank, MoonEP 7745ffa marks the first
top-k entry nonnegative and encodes later entries as -slot-1. Thus -1
targets slot zero. All in-range slots must be distinct, including padding.
Only masked routes may use out-of-range sentinels.

The switch changes this reference only. MoonEP 7745ffa already deduplicates.
Each mode reports the same three plan counts. remote_rows_without_dedup
and ideal_dedup_remote_rows count valid remote routes before and after
regrouping. signed_primary_remote_rows counts in-range nonnegative remote
destinations in the original plan, including padding. It describes the
encoded plan, not measured traffic. remote_rows follows the selected mode.
Bytes count logical remote activation payload, excluding metadata, routing
weights and local copies. CPU replay time does not predict device latency.

To capture one eager step of MoonEPPrepareAndFinalize.prepare, use a fresh
directory for the same layer and EP group. Before _pad_to_capacity replaces
negative expert IDs, keep the route mask on each rank. Exclude any existing
padded tokens too. A zero weight alone does not identify padding.

    keep = topk_ids >= 0

Immediately after dispatch, save its padded inputs and original signed dst.
Use the logical stride plan.NvS, which can exceed the last segment end.

    from vllm.distributed import get_ep_group

    rank = get_ep_group().rank_in_group
    valid = torch.zeros_like(topk_ids, dtype=torch.bool)
    valid[:keep.size(0)] = keep
    part = {"x": a1.detach().cpu(), "weights": topk_weights.detach().cpu(),
            "dst": plan.dst.cpu(), "valid": valid.cpu(), "nvs": plan.NvS,
            "ranks": plan.R}
    torch.save(part, f"rank-{rank}.pt")

Collect the files and stack them offline in EP rank order. The snapshot has
x [R,S,H], dst [R,S*K], FP32 weights and boolean valid [R,S,K].

    import torch

    def read(rank):
        return torch.load(f"rank-{rank}.pt", map_location="cpu", weights_only=True)

    first = read(0)
    parts = [first] + [read(i) for i in range(1, first["ranks"])]
    assert all(p["nvs"] == first["nvs"] and p["ranks"] == len(parts) for p in parts)
    keys = ("x", "dst", "weights", "valid")
    data = {k: torch.stack([p[k] for p in parts]) for k in keys}
    torch.save({**data, "nvs": first["nvs"]}, "plan.pt")
"""

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from typing import BinaryIO, NamedTuple

import torch


@dataclass
class Plan:
    x: torch.Tensor
    dst: torch.Tensor
    weights: torch.Tensor
    valid: torch.Tensor
    nvs: int


@dataclass
class Result:
    hidden: torch.Tensor
    weights: torch.Tensor
    remote_rows: int
    remote_bytes: int


class RemoteRowCounts(NamedTuple):
    remote_rows_without_dedup: int
    signed_primary_remote_rows: int
    ideal_dedup_remote_rows: int


def _decode_slots(signed: torch.Tensor) -> torch.Tensor:
    return torch.where(signed < 0, -signed - 1, signed)


def _validate_plan(plan: Plan, *, check_primaries: bool) -> None:
    x, dst, weights, valid = plan.x, plan.dst, plan.weights, plan.valid
    if type(plan.nvs) is not int or plan.nvs <= 0:
        raise ValueError("nvs must be a positive integer")
    if x.ndim != 3 or weights.ndim != 3 or weights.shape[:2] != x.shape[:2]:
        raise ValueError("Expected weights [R,S,K] matching x [R,S,H]")
    ranks, tokens, hidden = x.shape
    if hidden == 0 or weights.size(2) == 0:
        raise ValueError("Hidden size H and top-k K must be positive")
    if weights.dtype != torch.float32 or valid.dtype != torch.bool:
        raise ValueError("Expected FP32 weights and a boolean valid mask")
    if valid.shape != weights.shape or dst.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected valid [R,S,K] and integer destinations")
    if dst.shape not in (weights.shape, (ranks, tokens * weights.size(2))):
        raise ValueError("Expected dst [R,S,K] or [R,S*K]")

    # Masking changes the replay workload, but every original in-range route
    # still owns a slot. Only masked out-of-range sentinels can be ignored.
    signed = dst.reshape_as(valid).long()
    slots = _decode_slots(signed)
    in_range = slots < ranks * plan.nvs
    if (valid & ~in_range).any():
        raise ValueError("Valid routes need in-range destination slots")
    used = slots[in_range]
    if used.unique().numel() != used.numel():
        raise ValueError("Routes need distinct destination slots, including padding")
    if check_primaries:
        _validate_primary_encoding(signed, slots // plan.nvs, ranks)


def _valid_routes(plan: Plan) -> tuple[torch.Tensor, torch.Tensor]:
    """Return destination slots and (source rank, token, destination rank) keys."""
    ranks, tokens, _ = plan.x.shape
    source, token, _ = plan.valid.nonzero(as_tuple=True)
    slots = _decode_slots(plan.dst.reshape_as(plan.valid)[plan.valid].long())
    # Recompute groups after filtering, even if a saved primary is invalid.
    # The source token identifies an activation, never its per-expert weight.
    send_keys = (source * tokens + token) * ranks + slots // plan.nvs
    return slots, send_keys


def remote_row_counts(plan: Plan, *, check_primaries: bool = False) -> RemoteRowCounts:
    """Allow inspection of malformed primary flags unless checking for replay."""
    _validate_plan(plan, check_primaries=check_primaries)
    ranks, tokens, _ = plan.x.shape
    _, keys = _valid_routes(plan)
    source_ranks = keys // (tokens * ranks)
    remote = keys[source_ranks != keys % ranks]

    # A masked primary can still have valid duplicates. Use the unfiltered
    # signs and exclude out-of-range padding sentinels.
    signed = plan.dst.reshape_as(plan.valid).long()
    source = torch.arange(ranks)[:, None, None]
    dest = signed // plan.nvs
    primary = (signed >= 0) & (dest < ranks) & (dest != source)
    return RemoteRowCounts(
        remote_rows_without_dedup=remote.numel(),
        signed_primary_remote_rows=int(primary.sum()),
        ideal_dedup_remote_rows=remote.unique().numel(),
    )


def _validate_primary_encoding(
    signed: torch.Tensor, destinations: torch.Tensor, ranks: int
) -> None:
    # MoonEP elects the smallest top-k index on the receiving rank. Group
    # destinations stably within each source token to preserve that order.
    dest, order = destinations.sort(dim=-1, stable=True)
    first = torch.ones_like(dest, dtype=torch.bool)
    first[..., 1:] = dest[..., 1:] != dest[..., :-1]
    primary = signed.gather(-1, order) >= 0
    # An in-range primary can be masked while its duplicates remain valid.
    bad = (dest < ranks) & (primary != first)
    if bad.any():
        src, token, i = bad.nonzero()[0].tolist()
        raise ValueError(
            "Expected exactly one primary at the first top-k occurrence for "
            f"source={src}, token={token}, destination={dest[src, token, i].item()} "
            f"(invalid flag at k={order[src, token, i].item()})"
        )


def replay(plan: Plan, *, dedup: bool) -> Result:
    """Check the original layout before replaying the valid routes."""
    _validate_plan(plan, check_primaries=True)
    return _replay(plan, dedup=dedup)


def _replay(plan: Plan, *, dedup: bool) -> Result:
    x, weights, valid = plan.x, plan.weights, plan.valid
    ranks, tokens, hidden = x.shape
    slots, send_keys = _valid_routes(plan)
    if dedup:
        send_keys, restore = torch.unique(send_keys, return_inverse=True)
    else:
        restore = torch.arange(send_keys.numel())
    send_tokens = send_keys // ranks
    remote_rows = int((send_tokens // tokens != send_keys % ranks).sum())
    payload = x.flatten(0, 1)[send_tokens]

    # Each valid top-k slot receives its own row and FP32 weight. Remaining
    # positions are zero here to make the two reference layouts comparable.
    received = x.new_zeros((ranks, plan.nvs, hidden))
    received.flatten(0, 1)[slots] = payload[restore]
    received_weights = weights.new_zeros((ranks, plan.nvs))
    received_weights.view(-1)[slots] = weights[valid]
    return Result(
        received, received_weights, remote_rows, remote_rows * hidden * x.element_size()
    )


def synthetic_plan(sizes: list[int], topk: int, hidden: int, fanout: int) -> Plan:
    """Create a repeatable plan with fanout distinct destinations per token."""
    ranks, tokens = len(sizes), max(sizes, default=0)
    if tokens <= 0 or min(sizes) < 0 or hidden <= 0:
        raise ValueError("Need nonnegative sizes, at least one token and positive H")
    if not 1 <= fanout <= min(ranks, topk):
        raise ValueError("fanout must be in [1, min(ranks, topk)]")
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(ranks, tokens, hidden, dtype=torch.bfloat16, generator=rng)
    weights = torch.randn(ranks, tokens, topk, generator=rng).softmax(-1)
    source = torch.arange(ranks)[:, None, None]
    token = torch.arange(tokens)[None, :, None]
    k = torch.arange(topk)[None, None, :]
    valid = (token < torch.tensor(sizes)[:, None, None]).expand_as(weights)
    target = (source + token + 1 + k % fanout) % ranks
    # For fixed (token, k), mapping source to target is a permutation.
    nvs = tokens * topk
    slot = target * nvs + token * topk + k
    dst = torch.where(k < fanout, slot, -slot - 1).int()
    return Plan(x, dst, weights, valid, nvs)


def load_plan(source: str | BinaryIO) -> Plan:
    """Read a tensor-only replay snapshot, without importing MoonEP."""
    return Plan(**torch.load(source, map_location="cpu", weights_only=True))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--plan", help="Replay a saved snapshot instead of synthetic routes"
    )
    parser.add_argument("--tokens", default="128,128,128,128", help="Counts by rank")
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--fanout", type=int, default=2)
    parser.add_argument("--mode", choices=["both", "on", "off"], default="both")
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()
    if args.iters < 1:
        parser.error("--iters must be positive")

    if args.plan:
        plan = load_plan(args.plan)
    else:
        sizes = [int(t) for t in args.tokens.split(",")]
        plan = synthetic_plan(sizes, args.topk, args.hidden, args.fanout)

    # Validate this fixed snapshot once, outside both replay modes and timing.
    counts = remote_row_counts(plan, check_primaries=True)
    baseline = None
    for mode in ["off", "on"] if args.mode == "both" else [args.mode]:
        dedup = mode == "on"
        result = _replay(plan, dedup=dedup)
        if baseline is not None:
            torch.testing.assert_close(result.hidden, baseline.hidden, atol=0, rtol=0)
            torch.testing.assert_close(result.weights, baseline.weights, atol=0, rtol=0)
        baseline = result
        times = []
        for _ in range(args.iters):
            start = time.perf_counter_ns()
            _replay(plan, dedup=dedup)
            times.append((time.perf_counter_ns() - start) / 1e6)
        print(
            json.dumps(
                {
                    "dedup": mode,
                    "valid_routes": int(plan.valid.sum()),
                    **counts._asdict(),
                    "remote_rows": result.remote_rows,
                    "remote_activation_bytes": result.remote_bytes,
                    "cpu_replay_median_ms": round(statistics.median(times), 4),
                }
            )
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
