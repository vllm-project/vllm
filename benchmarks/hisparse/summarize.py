# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate and summarize paired timing and KV copy measurements."""

import json
from math import ceil
from statistics import mean, median

POLICIES = ("native", "layer-lru")
PASSES = ("timing", "h2d")
METRICS = {
    "mean_tpot_ms": "Mean TPOT (ms)",
    "p95_tpot_ms": "P95 TPOT (ms)",
    "shared_prefix_tpot_ms": "Shared-prefix mean TPOT (ms)",
    "independent_prefix_tpot_ms": "Independent-prefix mean TPOT (ms)",
    "throughput_tok_s": "Output throughput (tok/s)",
    "decode_h2d_gib": "Decode KV H2D (GiB)",
}


def _read_json(path):
    return json.loads(path.read_text())


def _budget(run):
    return [
        {k: v for k, v in rank.items() if k != "library"} for rank in run["workspace"]
    ]


def _token_parity(native, shared, output_tokens):
    prefixes = []
    for left, right in zip(native["requests"], shared["requests"], strict=True):
        prefixes.append(
            next(
                (
                    i
                    for i, (x, y) in enumerate(
                        zip(left["token_ids"], right["token_ids"], strict=True)
                    )
                    if x != y
                ),
                output_tokens,
            )
        )
    return {
        "matching_requests": prefixes.count(output_tokens),
        "median_common_prefix": median(prefixes),
    }


def summarize(root, config):
    expected = [
        (request["name"], request["prompt_sha256"]) for request in config["workload"]
    ]
    output_tokens = config["output_tokens"]
    runs = {}
    budget = None
    measurements = {}
    for policy in POLICIES:
        timing, counted = (
            _read_json(root / policy / f"{name}.json") for name in PASSES
        )
        if timing["counters"] is not None or counted["counters"] is None:
            raise ValueError(f"{policy}: timing and H2D must use separate passes.")
        for run in (timing, counted):
            if budget is None:
                budget = _budget(run)
            if _budget(run) != budget:
                raise ValueError(
                    f"{policy}/{run['pass']}: KV or workspace budgets differ."
                )
            actual = [
                (request["name"], request["prompt_sha256"])
                for request in run["requests"]
            ]
            if actual != expected or any(
                len(request["token_ids"]) != output_tokens
                for request in run["requests"]
            ):
                raise ValueError(
                    f"{policy}/{run['pass']}: requests or output lengths differ."
                )
            if run["output_tokens"] != len(expected) * output_tokens:
                raise ValueError(
                    f"{policy}/{run['pass']}: incorrect output token count."
                )
        runs[policy] = (timing, counted)
        records = timing["requests"]
        times = sorted(request["tpot_ms"] for request in records)
        copy_bytes = sum(rank["decode_kv_h2d_bytes"] for rank in counted["counters"])
        measurements[policy] = {
            "mean_tpot_ms": mean(times),
            "p95_tpot_ms": times[ceil(0.95 * len(times)) - 1],
            "shared_prefix_tpot_ms": mean(
                r["tpot_ms"] for r in records if r["prefix_group"] is not None
            ),
            "independent_prefix_tpot_ms": mean(
                r["tpot_ms"] for r in records if r["prefix_group"] is None
            ),
            "throughput_tok_s": timing["output_tokens"] / timing["wall_seconds"],
            "wall_seconds": timing["wall_seconds"],
            "decode_h2d_bytes": copy_bytes,
            "decode_h2d_gib": copy_bytes / 1024**3,
            "timing_preemptions": sum(r["preemptions"] for r in records),
            "counted_preemptions": sum(r["preemptions"] for r in counted["requests"]),
            "timing_cached_prompt_tokens": sum(r["cached_tokens"] for r in records),
            "counted_cached_prompt_tokens": sum(
                r["cached_tokens"] for r in counted["requests"]
            ),
            "shared_calls_per_rank": [r["shared_calls"] for r in counted["counters"]],
        }

    before, after = (measurements[policy] for policy in POLICIES)
    timing_a, counted_a = runs["native"]
    timing_b, counted_b = runs["layer-lru"]
    return {
        "measurements": measurements,
        "delta_percent": {key: 100 * (after[key] / before[key] - 1) for key in METRICS},
        "timing_token_parity": _token_parity(timing_a, timing_b, output_tokens),
        "h2d_token_parity": _token_parity(counted_a, counted_b, output_tokens),
        "budget": {
            "requested_kv_bytes_per_rank": config["kv_bytes_per_rank"],
            "host_gib_per_replica": config["host_gib"],
            "ranks": budget,
        },
        "timing_order": list(POLICIES),
    }


def print_summary(summary):
    before, after = (summary["measurements"][policy] for policy in POLICIES)
    for key, label in METRICS.items():
        delta = summary["delta_percent"][key]
        print(f"{label}: {before[key]:.2f} -> {after[key]:.2f} ({delta:+.2f}%)")
