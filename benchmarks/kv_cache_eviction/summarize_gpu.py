#!/usr/bin/env python3
"""Summarize real vLLM GPU A/B CSVs against the native LRU baseline."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RESULTS = Path("/home/jhb/vllm-opt/vllm-kv-cache/benchmarks/kv_cache_eviction/results")
METRICS = (
    "ttft_p50_ms",
    "ttft_p95_ms",
    "cache_hit_rate",
    "wall_seconds",
    "output_tokens_per_s",
)
POLICY_ORDER = ["2q", "arc", "prefix_cost_2q"]
WORKLOAD_ORDER = ["shared", "scan", "multi_session", "mixed"]


def as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def load_rows(tag_prefix: str) -> tuple[list[dict[str, Any]], list[Path]]:
    rows: list[dict[str, Any]] = []
    paths = sorted(RESULTS.glob(f"vllm_{tag_prefix}_*.csv"))
    for path in paths:
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("ttft_count") and int(float(row["ttft_count"])) > 0:
                    rows.append(row)
    return rows, paths


def summarize(rows: list[dict[str, Any]], paths: list[Path],
              tag_prefix: str) -> dict[str, Any]:
    by_key = {(r["workload"], int(r["seed"]), r["policy"]): r for r in rows}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["policy"] != "native":
            grouped[(row["workload"], row["policy"])].append(row)

    summaries: list[dict[str, Any]] = []
    for (workload, policy), policy_rows in sorted(
        grouped.items(),
        key=lambda item: (
            WORKLOAD_ORDER.index(item[0][0]) if item[0][0] in WORKLOAD_ORDER else 99,
            POLICY_ORDER.index(item[0][1]) if item[0][1] in POLICY_ORDER else 99,
        ),
    ):
        paired: dict[str, list[float]] = {metric: [] for metric in METRICS}
        for row in policy_rows:
            seed = int(row["seed"])
            base = by_key.get((workload, seed, "native"))
            if base is None:
                continue
            for metric in METRICS:
                a, b = as_float(row.get(metric)), as_float(base.get(metric))
                if a is not None and b is not None and b != 0:
                    paired[metric].append((a - b) / b * 100.0)

        entry: dict[str, Any] = {
            "workload": workload,
            "policy": policy,
            "n_seeds": len(policy_rows),
        }
        for metric in METRICS:
            policy_vals = [v for v in (as_float(r.get(metric)) for r in policy_rows)
                           if v is not None]
            native_vals = []
            for row in policy_rows:
                base = by_key.get((workload, int(row["seed"]), "native"))
                value = as_float(base.get(metric)) if base else None
                if value is not None:
                    native_vals.append(value)
            entry[f"native_mean_{metric}"] = mean(native_vals)
            entry[f"policy_mean_{metric}"] = mean(policy_vals)
            entry[f"paired_delta_pct_{metric}"] = mean(paired[metric])
        summaries.append(entry)

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tag_prefix": tag_prefix,
        "source_files": [p.name for p in paths],
        "n_rows": len(rows),
        "interpretation": (
            "Real RTX 5060 + Qwen3-0.6B measurements. Offline batched generate, "
            "prefix cache reset before every case, 3 seeds per workload. "
            "Paired deltas are relative to native LRU. Small deltas within seed "
            "noise must not be presented as stable performance wins."
        ),
        "summaries": summaries,
    }


def fmt(value: float | None, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}{suffix}"


def markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Real GPU A/B summary",
        "",
        f"Created: {result['created_utc']}",
        f"Rows: {result['n_rows']}",
        "",
        result["interpretation"],
        "",
    ]
    for workload in WORKLOAD_ORDER:
        entries = [e for e in result["summaries"] if e["workload"] == workload]
        if not entries:
            continue
        lines.extend([
            f"## {workload}",
            "",
            "| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for e in entries:
            lines.append(
                "| {policy} | {n} | {p50} | {p50d} | {p95} | {p95d} | {hit} | {hitd} | {wall} | {walld} | {tps} | {tpsd} |".format(
                    policy=e["policy"],
                    n=e["n_seeds"],
                    p50=fmt(e["policy_mean_ttft_p50_ms"]),
                    p50d=fmt(e["paired_delta_pct_ttft_p50_ms"], "%"),
                    p95=fmt(e["policy_mean_ttft_p95_ms"]),
                    p95d=fmt(e["paired_delta_pct_ttft_p95_ms"], "%"),
                    hit=fmt(e["policy_mean_cache_hit_rate"]),
                    hitd=fmt(e["paired_delta_pct_cache_hit_rate"], "%"),
                    wall=fmt(e["policy_mean_wall_seconds"]),
                    walld=fmt(e["paired_delta_pct_wall_seconds"], "%"),
                    tps=fmt(e["policy_mean_output_tokens_per_s"]),
                    tpsd=fmt(e["paired_delta_pct_output_tokens_per_s"], "%"),
                )
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag-prefix", default="gpu_ab",
                    help="CSV filename prefix after vllm_, e.g. gpu_ab or small_ab")
    args = ap.parse_args()

    rows, paths = load_rows(args.tag_prefix)
    result = summarize(rows, paths, args.tag_prefix)
    (RESULTS / f"{args.tag_prefix}_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (RESULTS / f"{args.tag_prefix}_summary.md").write_text(
        markdown(result), encoding="utf-8")
    print(json.dumps({
        "rows": result["n_rows"],
        "summaries": len(result["summaries"]),
        "files": result["source_files"],
    }, indent=2))


if __name__ == "__main__":
    main()
