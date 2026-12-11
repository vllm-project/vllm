#!/usr/bin/env python3
"""Real vLLM A/B benchmark: Qwen3-0.6B on RTX 5060 with APC enabled.

STATUS: SCRIPT READY; requires the full cu132 vLLM environment.
It is intentionally defensive about metrics field names because vLLM's
RequestOutput.metrics schema varies between commits.

Example:
    VLLM_KV_EVICTION_POLICY=prefix_cost_2q python run_vllm_bench.py --tag pc2q
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

MODEL = "Qwen3-0.6B"


def build_prompts(workload: str, n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    sys_a = ("You are a careful assistant. Follow the system rules exactly. " * 24)
    sys_b = ("You are a terse reviewer. Answer with short bullets. " * 24)
    if workload == "shared":
        return [sys_a + f" Question {i}: summarize this request briefly." for i in range(n)]
    if workload == "scan":
        return [
            "".join(rng.choice("abcdefghijklmnopqrstuvwxyz ") for _ in range(900))
            + f" ID-{seed}-{i}" for i in range(n)
        ]
    if workload == "multi_session":
        prefixes = [sys_a, sys_b] + [f"Tenant {s} policy. " * 24 for s in range(2, 6)]
        weights = [35, 35, 6, 6, 9, 9]
        return [
            rng.choices(prefixes, weights=weights, k=1)[0]
            + f" Turn {i}: give one sentence." for i in range(n)
        ]
    if workload == "mixed":
        out = []
        for i in range(n):
            if i < n // 3:
                out.append(sys_a + f" Phase0 request {i}.")
            elif i < 2 * n // 3:
                out.append("".join(rng.choice("abcdefghijklmnopqrstuvwxyz ")
                                   for _ in range(900)) + f" ID-{i}")
            else:
                out.append(sys_a + f" Phase2 request {i}.")
        return out
    raise ValueError(workload)


def metric_value(obj, *names, default=None):
    for name in names:
        v = getattr(obj, name, None)
        if v is not None:
            return v
    return default


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workload", default="multi_session")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="gpu_ab")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "benchmarks"
                    / "kv_cache_eviction" / "results")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams  # noqa: E402

    policy = os.environ.get("VLLM_KV_EVICTION_POLICY", "native")
    llm = LLM(
        model=MODEL,
        enable_prefix_caching=True,
        max_model_len=1024,
        gpu_memory_utilization=0.55,
        trust_remote_code=False,
    )
    # Warm-up: one short request so CUDA graphs / kernels are ready.
    llm.generate(["warm up"], SamplingParams(max_tokens=1))

    prompts = build_prompts(args.workload, args.n, args.seed)
    sampling = SamplingParams(max_tokens=8, temperature=0.0, seed=args.seed)
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling)
    wall = time.perf_counter() - t0

    ttfts: list[float] = []
    for out in outputs:
        m = getattr(out, "metrics", None)
        if m is None:
            continue
        first = metric_value(m, "first_token_time", "first_token_ts")
        arrival = metric_value(m, "arrival_time", "request_arrival_time")
        if first is not None and arrival is not None:
            ttfts.append(float(first) - float(arrival))

    args.out.mkdir(parents=True, exist_ok=True)
    row = {
        "tag": args.tag,
        "utc": datetime.now(timezone.utc).isoformat(),
        "policy": policy,
        "workload": args.workload,
        "seed": args.seed,
        "n_requests": args.n,
        "model": MODEL,
        "gpu": "RTX 5060 Laptop 8GB",
        "ttft_count": len(ttfts),
        "ttft_p50_ms": statistics.median(ttfts) * 1000 if ttfts else "",
        "ttft_p95_ms": (sorted(ttfts)[int(0.95 * (len(ttfts) - 1))] * 1000
                        if ttfts else ""),
        "wall_seconds": wall,
        "generated_tokens": sum(len(o.outputs[0].token_ids) for o in outputs
                                if o.outputs),
        "note": "APC enabled; capacity/seed fixed; single run (repeat for stats)",
    }
    csv_path = args.out / f"vllm_{args.tag}.csv"
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if write_header:
            w.writeheader()
        w.writerow(row)
    (args.out / f"vllm_{args.tag}.json").write_text(
        json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(row, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
