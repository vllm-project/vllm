#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark: per-hook CPU cost of the eviction policies.

Pure stdlib, no GPU, no torch. Answers the question "how much does one
on_hit / on_free / victim selection cost?" at candidate-set sizes that a
single-step scheduler can realistically hold (8k blocks ~ 1 GB of 128-token
KV cache, far beyond a 8 GB consumer card).

The numbers include Python call overhead and therefore bound the policy
layer from above; they are not end-to-end latency claims.
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vllm.v1.core.eviction_policy import Access, make_policy  # noqa: E402

POLICIES = ("2q", "arc", "prefix_cost_2q")
SCALES = (512, 2048, 8192)


def make_access(i: int, *, ref_cnt: int = 0, request_id: str | None = None) -> Access:
    """Mimic what BlockPool._policy_access builds for a cached block."""
    return Access(
        block_id=i,
        ref_cnt=ref_cnt,
        block_hash=f"hash-{i:08d}".encode() + b"\x00\x01",
        token_cost=16.0,
        prefix_position=i % 64,
        chain_length=1 + (i % 4),
        request_id=request_id,
    )


def timeit(fn, n: int) -> float:
    """Return mean ns per call over n calls."""
    t0 = time.perf_counter_ns()
    for _ in range(n):
        fn()
    return (time.perf_counter_ns() - t0) / n


def bench_policy(name: str, scale: int, iters: int) -> list[dict]:
    policy = make_policy(name, scale * 2)
    accesses = [make_access(i) for i in range(scale)]
    # Fill the candidate set exactly the way BlockPool does: only on_free adds.
    for acc in accesses:
        policy.on_free(acc)

    hit_target = accesses[0]
    free_target = accesses[1]
    rows: list[dict] = []

    def record(hook: str, ns: float, calls: int = 1) -> None:
        rows.append({
            "policy": name,
            "scale": scale,
            "hook": hook,
            "ns_per_call": round(ns, 1),
            "us_per_call": round(ns / 1e3, 4),
            "calls_per_op": calls,
        })

    # on_hit on a pinned block: the path that the native LRU cannot even see.
    pinned = make_access(scale + 1, ref_cnt=1)
    record("on_hit(pinned)", timeit(lambda: policy.on_hit(pinned), iters))

    # on_free -> candidate insert (steady state: re-add the same block).
    record("on_free", timeit(lambda: policy.on_free(free_target), iters))

    # on_pin: candidate leaves the evictable set.
    record("on_pin", timeit(lambda: policy.on_pin(free_target), iters))

    # on_evict bookkeeping.
    record("on_evict", timeit(lambda: policy.on_evict(free_target), iters))

    # candidates() is the O(N) reference used by tests/validate(); the hot path
    # uses is_candidate(), which must be O(1).
    record("candidates()", timeit(lambda: policy.candidates(), max(200, iters // 20)))
    record("is_candidate()", timeit(lambda: policy.is_candidate(scale // 2), iters))

    # victim selection, which is the only non-O(1)-looking path.
    record("evict(1)", timeit(lambda: policy.evict(1), max(200, iters // 20)))

    # Access construction cost paid by BlockPool on every event.
    meta = {"token_cost": 16.0, "prefix_position": 3, "chain_length": 4,
            "request_id": "req-1"}
    blk_hash = b"hash-00000007\x00\x01"

    def build_access() -> Access:
        m = meta.get(7, {})
        return Access(
            block_id=7,
            ref_cnt=0,
            block_hash=bytes(blk_hash),
            token_cost=float(m.get("token_cost", 16.0)),
            prefix_position=int(m.get("prefix_position", 0)),
            chain_length=int(m.get("chain_length", 1)),
            request_id=m.get("request_id"),
        )

    record("Access()", timeit(build_access, iters))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=20000)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    rows: list[dict] = []
    for scale in SCALES:
        for name in POLICIES:
            rows.extend(bench_policy(name, scale, args.iters))

    # Aggregate: per-event cost also implies a per-step cost, because a step
    # touches (hit + free) ~= 2 blocks in steady decode and up to `batch`
    # blocks when a prefill wave admits new requests.
    out_path = Path(args.out) if args.out else (
        Path(__file__).resolve().parent / "results" / "policy_overhead_cpu.csv"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'policy':<16}{'scale':>7}{'hook':<18}{'us/call':>10}")
    for row in rows:
        print(f"{row['policy']:<16}{row['scale']:>7}{row['hook']:<18}"
              f"{row['us_per_call']:>10.4f}")
    print(f"\nwrote {out_path}")

    # Conservative per-step estimate at 64 concurrent requests: each step
    # admits ~1 request (4 blocks) and retires ~1 request (4 blocks), so
    # ~8 free events + 8 hits, 8 candidate checks, one victim selection, and
    # one Access() per event.
    for name in POLICIES:
        sel = [r for r in rows if r["policy"] == name and r["scale"] == 2048]
        by_hook = {r["hook"]: r["us_per_call"] for r in sel}
        per_step = (
            8 * by_hook["on_free"] + 8 * by_hook["on_hit(pinned)"]
            + 8 * by_hook["is_candidate()"] + by_hook["evict(1)"]
            + 16 * by_hook["Access()"]
        )
        print(f"{name:<16} estimated us per scheduler step (64 in flight): {per_step:.2f}")


if __name__ == "__main__":
    raise SystemExit(main())
