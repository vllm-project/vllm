#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarise `vllm bench serve` JSON output into one table.

Reads every ``serving_*.json`` / ``prof_*.json`` under the results directory
and prints (and writes) a compact comparison. TTFT/TPOT spread is reported
because a hit-rate delta of ~1% is only meaningful if it clears the run-to-run
std, which this table makes visible instead of hiding behind a single mean.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

FIELDS = (
    "mean_ttft_ms",
    "std_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "p99_tpot_ms",
    "request_throughput",
    "output_throughput",
    "completed",
)


def load_rows(directory: Path) -> list[dict]:
    rows = []
    for path in sorted(directory.glob("*.json")):
        if not (path.name.startswith("serving_") or path.name.startswith("prof_")):
            continue
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
        parts = path.stem.split("_")
        # serving_<policy>_c<conc>  |  prof_<policy>_c<conc>_r<rep>
        policy = parts[1]
        conc = parts[2].lstrip("c")
        rep = parts[3].lstrip("r") if len(parts) > 3 else "1"
        row = {
            "policy": policy,
            "concurrency": int(conc),
            "run": int(rep),
            "file": path.name,
        }
        for field in FIELDS:
            row[field] = data.get(field)
        rows.append(row)
    rows.sort(key=lambda r: (r["policy"], r["concurrency"], r["run"]))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=str(Path(__file__).resolve().parent / "results"))
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    root = Path(args.dir)
    rows: list[dict] = []
    for sub in ("serving", "serving_profile"):
        folder = root / sub
        if folder.is_dir():
            rows.extend(load_rows(folder))
    if not rows:
        print("no serving results found")
        return 1

    header = ("policy", "conc", "run", "TTFT mean±std", "TTFT p99", "TPOT mean", "TPOT p99", "req/s", "out tok/s")
    print(f"{header[0]:<8}{header[1]:>5}{header[2]:>5}  {header[3]:>20}{header[4]:>10}{header[5]:>10}{header[6]:>9}{header[7]:>9}{header[8]:>10}")
    for row in rows:
        ttft = f"{row['mean_ttft_ms']:.1f}±{row['std_ttft_ms']:.1f}"
        print(
            f"{row['policy']:<8}{row['concurrency']:>5}{row['run']:>5}  {ttft:>20}"
            f"{row['p99_ttft_ms']:>10.1f}{row['mean_tpot_ms']:>10.2f}{row['p99_tpot_ms']:>9.2f}"
            f"{row['request_throughput']:>9.2f}{row['output_throughput']:>10.1f}"
        )

    out_path = Path(args.out) if args.out else root / "serving_summary.csv"
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
