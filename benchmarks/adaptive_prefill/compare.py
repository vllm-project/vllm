# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare two live runs only when workload and measurements are comparable."""

import argparse
import json
import math
from pathlib import Path


def completion_summary(run):
    requests = {}
    durations = {"short": [], "long": []}
    for row in run["requests"]:
        request_id = row["request"]
        kind = row["kind"]
        if request_id in requests or kind not in durations:
            raise ValueError("Invalid request ID or request kind")
        requests[request_id] = (kind, row["output_tokens"], row["finish_reason"])
        durations[kind].append(row["duration_ms"])
    for kind, values in durations.items():
        if len(values) != run["config"][f"{kind}_requests"]:
            raise ValueError(f"Incomplete {kind} request cohort")
    metrics = {}
    for kind, values in durations.items():
        metrics[f"{kind}_completion_p95_ms"] = (
            sorted(values)[math.ceil(0.95 * len(values)) - 1] if values else None
        )
    return requests, metrics


def compare(baseline, adaptive):
    for run in (baseline, adaptive):
        if run["evidence"] != "live_streaming_endpoint" or run["failures"]:
            raise ValueError("Need two successful live runs, not simulation evidence")
        if not run["all_long_requests_completed"]:
            raise ValueError("Long-prefill completion failed")
    ignored = {"url", "label", "output"}
    a = {k: v for k, v in baseline["config"].items() if k not in ignored}
    b = {k: v for k, v in adaptive["config"].items() if k not in ignored}
    if a != b:
        raise ValueError("Workload/model configuration differs")
    baseline_requests, baseline_completion = completion_summary(baseline)
    adaptive_requests, adaptive_completion = completion_summary(adaptive)
    if baseline_requests != adaptive_requests:
        raise ValueError("Request output token counts or finish reasons differ")
    metrics = (
        "decode_token_gap_p99_ms",
        "decode_stream_event_gap_p99_ms",
        "long_stream_event_gap_p99_ms",
        "short_ttft_p95_ms",
        "long_ttft_p95_ms",
        "output_tokens_per_s",
    )
    baseline_metrics = {key: baseline.get(key) for key in metrics} | baseline_completion
    adaptive_metrics = {key: adaptive.get(key) for key in metrics} | adaptive_completion
    result = {}
    for metric, x in baseline_metrics.items():
        y = adaptive_metrics[metric]
        result[metric] = {
            "baseline": x,
            "adaptive": y,
            "change_percent": (y / x - 1) * 100 if x and y is not None else None,
        }
    result["token_id_mismatch"] = token_id_mismatch(baseline, adaptive)
    result["note"] = (
        "Request matching checks output token counts and finish reasons. "
        "Token ID differences are diagnostic only. "
        "Hardware, server commit/config and idle load must also match; verify manually."
    )
    return result


def token_id_mismatch(baseline, adaptive):
    baseline_rows = {row["request"]: row for row in baseline["requests"]}
    counts = {
        kind: {
            "compared_tokens": 0,
            "mismatched_tokens": 0,
            "compared_requests": 0,
            "mismatched_requests": 0,
            "unavailable_requests": 0,
        }
        for kind in ("short", "long")
    }
    for row in adaptive["requests"]:
        stats = counts[row["kind"]]
        left = baseline_rows[row["request"]].get("output_token_ids")
        right = row.get("output_token_ids")
        if (
            left is None
            or right is None
            or len(left) != row["output_tokens"]
            or len(right) != len(left)
        ):
            stats["unavailable_requests"] += 1
            continue
        mismatches = sum(a != b for a, b in zip(left, right))
        stats["compared_tokens"] += len(left)
        stats["mismatched_tokens"] += mismatches
        stats["compared_requests"] += 1
        stats["mismatched_requests"] += int(mismatches > 0)
    for stats in counts.values():
        total = stats["compared_tokens"]
        stats["mismatch_rate"] = stats["mismatched_tokens"] / total if total else None
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline")
    p.add_argument("adaptive")
    args = p.parse_args()
    print(
        json.dumps(
            compare(
                json.loads(Path(args.baseline).read_text()),
                json.loads(Path(args.adaptive).read_text()),
            ),
            indent=2,
        )
    )
