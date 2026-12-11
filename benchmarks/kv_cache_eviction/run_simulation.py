#!/usr/bin/env python3
"""Run deterministic CPU trace experiments for all eviction policies.

Example (from repo root, with the lightweight venv activated)::

    python benchmarks/kv_cache_eviction/run_simulation.py \
        --capacity 32 --n-requests 300 --seeds 1 2 3

Outputs raw CSV + JSON summary into benchmarks/kv_cache_eviction/results/.
No GPU, torch or vLLM runtime is required.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from kv_cache_opt.simulator import SimPool, run_trace  # noqa: E402
from kv_cache_opt.workloads import WORKLOADS, generate  # noqa: E402

POLICIES = ["native_lru", "lru", "2q", "arc", "prefix_cost_2q"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capacity", type=int, default=32)
    ap.add_argument("--n-requests", type=int, default=300)
    ap.add_argument("--max-active", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--workloads", nargs="+", default=sorted(WORKLOADS))
    ap.add_argument("--policies", nargs="+", default=POLICIES)
    ap.add_argument("--out", type=Path,
                    default=REPO_ROOT / "benchmarks" / "kv_cache_eviction" / "results")
    ap.add_argument("--tag", default="cpu_trace")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / f"{args.tag}.csv"
    rows: list[dict[str, object]] = []
    fields: list[str] = []

    for workload in args.workloads:
        for seed in args.seeds:
            specs = generate(workload, seed, args.n_requests, args.capacity)
            for policy in args.policies:
                pool = SimPool(args.capacity, policy=policy)
                m = run_trace(pool, specs, max_active=args.max_active)
                row: dict[str, object] = {
                    "tag": args.tag,
                    "workload": workload,
                    "seed": seed,
                    "n_requests": args.n_requests,
                    "max_active": args.max_active,
                    "python": platform.python_version(),
                    "utc": datetime.now(timezone.utc).isoformat(),
                    **m,
                }
                if pool.invariant_errors:
                    raise RuntimeError(
                        f"invariant failure in {workload}/{seed}/{policy}: "
                        f"{pool.invariant_errors[:3]}"
                    )
                rows.append(row)
                for k in row:
                    if k not in fields:
                        fields.append(k)
                print(
                    f"{workload:14s} seed={seed} {policy:16s} "
                    f"block_hit={m['block_hit_rate']:.3f} "
                    f"token_hit={m['token_hit_rate']:.3f} "
                    f"recomputed={m['recomputed_tokens']:.0f} "
                    f"evict={m['evictions']} pinned_hits={m['pinned_hits']}"
                )

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "experiment": args.tag,
        "capacity": args.capacity,
        "n_requests_per_run": args.n_requests,
        "max_active": args.max_active,
        "seeds": args.seeds,
        "workloads": args.workloads,
        "policies": args.policies,
        "note": "Synthetic traces and a block-level model; not real vLLM TTFT.",
        "rows": rows,
    }
    (args.out / f"{args.tag}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nwrote {csv_path} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
