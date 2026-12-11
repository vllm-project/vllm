#!/usr/bin/env python3
"""Real vLLM A/B benchmark: Qwen3-0.6B on RTX 5060 with APC enabled.

One process starts one engine with one eviction policy, then runs every
workload/seed case in that engine. Prefix cache is reset before every case so
that cases are comparable and no cross-case cache state leaks.

Example:
    VLLM_KV_EVICTION_POLICY=prefix_cost_2q python run_vllm_bench.py \
        --workloads multi_session scan --seeds 1 2 3 --tag pc2q
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

MODEL = "/home/jhb/huggingface/Qwen3-0.6B"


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


def metric_value(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return default


def first_token_latency_ms(output: Any) -> float | None:
    """Extract TTFT, preferring vLLM's dedicated first_token_latency field."""
    metrics = getattr(output, "metrics", None)
    if metrics is None:
        return None

    latency = metric_value(metrics, "first_token_latency")
    if latency is not None and float(latency) > 0:
        return float(latency) * 1000.0

    first = metric_value(metrics, "first_token_ts", "first_token_time")
    if first is None or float(first) <= 0:
        return None

    # Engine-core timestamps share a monotonic clock; wall-clock arrival_time
    # must not be mixed with them. Prefer scheduled_ts, then queued_ts.
    for base_name in ("scheduled_ts", "queued_ts"):
        base = metric_value(metrics, base_name)
        if base is not None and float(base) > 0:
            value = (float(first) - float(base)) * 1000.0
            if value >= 0:
                return value
    return None


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workloads", nargs="+", default=["multi_session", "scan"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--tag", default="gpu_ab")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--policy", default=None,
                    help="Override VLLM_KV_EVICTION_POLICY for this process")
    ap.add_argument("--max-model-len", type=int, default=1024)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=None,
                    help="Fixed KV cache budget; forces eviction for A/B tests")
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "benchmarks"
                    / "kv_cache_eviction" / "results")
    args = ap.parse_args()

    policy = args.policy or os.environ.get("VLLM_KV_EVICTION_POLICY", "native")
    os.environ["VLLM_KV_EVICTION_POLICY"] = policy

    from vllm import LLM, SamplingParams  # noqa: E402

    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "enable_prefix_caching": True,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "trust_remote_code": False,
        # Per-request RequestStateStats (including TTFT) are only attached to
        # RequestOutput when the engine is collecting stats.
        "disable_log_stats": False,
    }
    if args.kv_cache_memory_bytes is not None:
        llm_kwargs["kv_cache_memory_bytes"] = args.kv_cache_memory_bytes
    llm = LLM(**llm_kwargs)
    # Warm up CUDA kernels and CUDA graphs once; reset_prefix_cache() below
    # removes this warm-up state before the measured cases.
    llm.generate(["warm up"], SamplingParams(max_tokens=1), use_tqdm=False)

    sampling = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=0.0,
        seed=args.seeds[0] if args.seeds else 0,
    )
    rows: list[dict[str, Any]] = []

    for workload in args.workloads:
        for seed in args.seeds:
            reset_ok = bool(llm.reset_prefix_cache())
            prompts = build_prompts(workload, args.n, seed)
            sampling.seed = seed

            t0 = time.perf_counter()
            outputs = llm.generate(prompts, sampling, use_tqdm=False)
            wall = time.perf_counter() - t0

            ttfts = [
                value for output in outputs
                if (value := first_token_latency_ms(output)) is not None
            ]
            prompt_tokens = sum(
                len(getattr(output, "prompt_token_ids", None) or []) for output in outputs
            )
            cached_tokens = sum(
                int(getattr(output, "num_cached_tokens", None) or 0) for output in outputs
            )
            generated_tokens = sum(
                len(output.outputs[0].token_ids) for output in outputs if output.outputs
            )

            row = {
                "utc": datetime.now(timezone.utc).isoformat(),
                "tag": args.tag,
                "policy": policy,
                "workload": workload,
                "seed": seed,
                "n_requests": args.n,
                "model": args.model,
                "gpu": "RTX 5060 Laptop 8GB",
                "max_model_len": args.max_model_len,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "kv_cache_memory_bytes": args.kv_cache_memory_bytes or "",
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
                "reset_prefix_cache_ok": reset_ok,
                "ttft_count": len(ttfts),
                "ttft_p50_ms": statistics.median(ttfts) if ttfts else "",
                "ttft_p95_ms": percentile(ttfts, 0.95) if ttfts else "",
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "cache_hit_rate": (cached_tokens / prompt_tokens) if prompt_tokens else "",
                "wall_seconds": wall,
                "generated_tokens": generated_tokens,
                "output_tokens_per_s": (generated_tokens / wall) if wall > 0 else "",
                "note": "APC enabled; reset before case; one engine per policy",
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / f"vllm_{args.tag}.csv"
    fieldnames = list(rows[0]) if rows else ["tag", "policy", "note"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "tag": args.tag,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "policy": policy,
        "engine": {
            "model": args.model,
            "gpu": "RTX 5060 Laptop 8GB",
            "enable_prefix_caching": True,
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "kv_cache_memory_bytes": args.kv_cache_memory_bytes,
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
        },
        "cases": rows,
    }
    json_path = args.out / f"vllm_{args.tag}.json"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
