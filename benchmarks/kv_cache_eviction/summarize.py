#!/usr/bin/env python3
"""Aggregate raw CSV experiment results into a readable table and deltas."""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def mean(rs: list[dict[str, str]], key: str) -> float:
    return statistics.mean(float(r[key]) for r in rs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=str(
        REPO_ROOT / "benchmarks" / "kv_cache_eviction" / "results"
        / "cpu_trace_final.csv"))
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        grouped[(r["workload"], r["policy"])].append(r)

    header = ("{:14s} {:16s} {:>9s} {:>9s} {:>9s} {:>8s} {:>8s} {:>8s}"
              .format("workload", "policy", "blk_hit", "tok_hit", "recomp",
                      "hit_us", "free_us", "vict_us"))
    print(header)
    print("-" * len(header))
    for (w, pol), rs in sorted(grouped.items()):
        print("{:14s} {:16s} {:9.4f} {:9.4f} {:9.0f} {:8.3f} {:8.3f} {:8.3f}".format(
            w, pol, mean(rs, "block_hit_rate"), mean(rs, "token_hit_rate"),
            mean(rs, "recomputed_tokens"), mean(rs, "policy_hit_us"),
            mean(rs, "policy_free_us"), mean(rs, "victim_select_us")))

    print("\nPrefixCostAware-2Q vs native LRU (mean across seeds):")
    for w in sorted({k[0] for k in grouped}):
        base = grouped[(w, "native_lru")]
        cand = grouped[(w, "prefix_cost_2q")]
        for key in ("block_hit_rate", "token_hit_rate", "recomputed_tokens"):
            b, c = mean(base, key), mean(cand, key)
            pct = (c - b) / b * 100 if b else 0.0
            print("{:14s} {:18s} native={:10.3f} pc2q={:10.3f} delta={:+9.3f} ({:+6.2f}%)"
                  .format(w, key, b, c, c - b, pct))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
