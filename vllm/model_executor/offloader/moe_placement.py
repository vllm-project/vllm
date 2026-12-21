# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Count-based placement of routed MoE experts between GPU and CPU memory.

Pure functions (standard library only): which experts stay in GPU memory, and
how one expert-major tensor splits into page-aligned GPU and CPU ranges.
"""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

PlacementPolicy = Literal["global", "per-layer"]
ExpertCounts = Mapping[int, Mapping[int, float]]

# A page straddling a GPU/CPU expert boundary goes to the GPU, so selected
# experts are read from GPU memory entirely; GPU memory may exceed the request
# by at most one page per boundary.
GPU_ROUNDS_UP = True


def _parse_id(key: str, what: str, path: str) -> int:
    if not key.isdigit():
        raise ValueError(f"{path}: {what} id {key!r} is not a non-negative integer")
    return int(key)


def load_expert_counts(path: str) -> dict[int, dict[int, float]]:
    """Parse `{layer_id: {expert_id: count}}` JSON, rejecting malformed ids and
    counts by name."""
    with open(path) as f:
        raw = json.load(f)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            f"{path}: expected a non-empty object {{layer: {{expert: count}}}}"
        )
    counts: dict[int, dict[int, float]] = {}
    for layer_key, experts in raw.items():
        layer = _parse_id(layer_key, "layer", path)
        if not isinstance(experts, dict):
            raise ValueError(f"{path}: layer {layer_key}: expected {{expert: count}}")
        counts[layer] = {}
        for expert_key, count in experts.items():
            expert = _parse_id(expert_key, f"layer {layer_key} expert", path)
            if (
                isinstance(count, bool)
                or not isinstance(count, (int, float))
                or not math.isfinite(count)
                or count < 0
            ):
                raise ValueError(
                    f"{path}: layer {layer_key} expert {expert_key}: count "
                    f"{count!r} is not a finite non-negative number"
                )
            counts[layer][expert] = float(count)
    return counts


def check_expert_ids(counts: ExpertCounts, num_experts: int, path: str) -> None:
    """Fail on expert ids the model does not have."""
    for layer, experts in counts.items():
        bad = sorted(e for e in experts if e >= num_experts)
        if bad:
            raise ValueError(
                f"{path}: layer {layer} has expert ids {bad[:8]} >= the model's "
                f"{num_experts} routed experts (ids must be global logical ids)"
            )


def num_gpu_experts(num_pairs: int, expert_bytes: int, cpu_bytes: int) -> int:
    """(layer, expert) pairs kept on the GPU when at least `cpu_bytes` of
    expert weights must move to the CPU."""
    return num_pairs - min(num_pairs, math.ceil(cpu_bytes / expert_bytes))


def select_gpu_experts(
    counts: ExpertCounts,
    layers: Sequence[int],
    experts: Sequence[int],
    num_gpu: int,
    policy: PlacementPolicy,
) -> dict[int, frozenset[int]]:
    """The experts of each layer kept on the GPU, `num_gpu` pairs in total.

    "global" takes the most-routed (layer, expert) pairs; "per-layer" the
    `num_gpu // len(layers)` most-routed experts of every layer. Missing
    experts count as 0; ties go to the lower layer id, then the lower expert id.
    """
    count = lambda layer, e: counts.get(layer, {}).get(e, 0.0)  # noqa: E731
    gpu: dict[int, set[int]] = {layer: set() for layer in layers}
    if policy == "global":
        pairs = sorted(
            ((layer, e) for layer in layers for e in experts),
            key=lambda p: (-count(*p), p[0], p[1]),
        )
        for layer, e in pairs[: max(num_gpu, 0)]:
            gpu[layer].add(e)
    elif policy == "per-layer":
        k = max(num_gpu, 0) // len(layers) if layers else 0
        for layer in layers:
            ranked = sorted(experts, key=lambda e: (-count(layer, e), e))
            gpu[layer] = set(ranked[:k])
    else:
        raise ValueError(f"unknown placement policy {policy!r}")
    return {layer: frozenset(s) for layer, s in gpu.items()}


def gpu_hit_rate(
    counts: Mapping[int, float], gpu_experts: frozenset[int]
) -> float | None:
    """Fraction of one layer's routed tokens served by GPU-resident experts."""
    total = sum(counts.values())
    return sum(counts.get(e, 0.0) for e in gpu_experts) / total if total else None


@dataclass(frozen=True)
class PageRange:
    """Byte range `[begin, end)` of a mapping bound to one memory."""

    begin: int
    end: int
    on_gpu: bool


def page_ranges(
    slab_bytes: int,
    on_gpu: Sequence[bool],
    page_size: int,
    gpu_rounds_up: bool = GPU_ROUNDS_UP,
) -> list[PageRange]:
    """Split `len(on_gpu)` consecutive expert slabs of `slab_bytes` each into
    page-aligned ranges that cover the page-rounded mapping without gaps or
    overlap. Each boundary between a GPU and a CPU run snaps outward from the
    GPU run if `gpu_rounds_up`, else inward; a run that collapses to nothing
    adds its bytes to its neighbour."""
    if not on_gpu or slab_bytes <= 0 or page_size <= 0:
        raise ValueError(f"bad layout: {len(on_gpu)=} {slab_bytes=} {page_size=}")
    runs: list[tuple[int, bool]] = []  # (end byte, on_gpu) of maximal runs
    for i, gpu in enumerate(on_gpu):
        if runs and runs[-1][1] == gpu:
            runs[-1] = ((i + 1) * slab_bytes, gpu)
        else:
            runs.append(((i + 1) * slab_bytes, gpu))
    mapped = -(-len(on_gpu) * slab_bytes // page_size) * page_size
    ranges: list[PageRange] = []
    begin = 0
    for i, (end, gpu) in enumerate(runs):
        if i == len(runs) - 1:
            end = mapped
        else:
            grow = gpu == gpu_rounds_up
            end = (-(-end // page_size) if grow else end // page_size) * page_size
            end = max(end, begin)
        if end == begin:
            continue
        if ranges and ranges[-1].on_gpu == gpu:
            ranges[-1] = PageRange(ranges[-1].begin, end, gpu)
        else:
            ranges.append(PageRange(begin, end, gpu))
        begin = end
    assert ranges[0].begin == 0 and ranges[-1].end == mapped
    assert all(a.end == b.begin for a, b in zip(ranges, ranges[1:]))
    assert all(r.begin % page_size == 0 and r.end % page_size == 0 for r in ranges)
    return ranges


def gpu_bytes(ranges: Sequence[PageRange], nbytes: int) -> int:
    """Bytes of `[0, nbytes)` that `ranges` bind to the GPU."""
    return sum(max(0, min(r.end, nbytes) - r.begin) for r in ranges if r.on_gpu)
