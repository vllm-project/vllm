# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark RL weight-checker latency on a dedicated running vLLM server."""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import requests


def main(args: argparse.Namespace) -> None:
    session = requests.Session()

    def post(path: str, body=None) -> dict:
        response = session.post(f"{args.url}{path}", json=body, timeout=600)
        response.raise_for_status()
        return response.json()

    def generate() -> str:
        return post(
            "/v1/completions",
            {
                "model": args.model,
                "prompt": "The capital of France is",
                "temperature": 0,
                "max_tokens": 8,
            },
        )["choices"][0]["text"]

    before = generate()
    post("/pause?mode=abort")
    results: dict[str, list[float]] = {"sha256": [], "blake3": []}
    baselines = {}
    try:

        def checksum(algorithm: str) -> dict[str, str]:
            response = post(
                "/weight_checker", {"action": "checksum", "hash_algorithm": algorithm}
            )
            assert response["hash_algorithm"] == algorithm
            return response["checksums"]

        for algorithm in results:
            baselines[algorithm] = checksum(algorithm)
            for _ in range(args.warmup - 1):
                assert checksum(algorithm) == baselines[algorithm]
        assert baselines["sha256"].keys() == baselines["blake3"].keys()

        rng = random.Random(0)
        for _ in range(args.repetitions):
            for algorithm in rng.sample(list(results), k=2):
                start = time.perf_counter_ns()
                digest = checksum(algorithm)
                results[algorithm].append((time.perf_counter_ns() - start) / 1e6)
                assert digest == baselines[algorithm]

        for algorithm, baseline in baselines.items():
            response = post(
                "/weight_checker",
                {
                    "action": "compare",
                    "hash_algorithm": algorithm,
                    "baseline_hash_algorithm": algorithm,
                    "baseline": baseline,
                },
            )
            assert response["match"] and not response["mismatches"]
    finally:
        post("/resume")

    after = generate()
    session.close()
    assert before == after, "Generation changed after checksum calls"
    result = {
        "model": args.model,
        "tensor_count": len(baselines["sha256"]),
        "warmups_per_algorithm": args.warmup,
        "repetitions_per_algorithm": args.repetitions,
        "generation_unchanged": True,
        "methods": {
            algorithm: {
                "samples_ms": samples,
                "mean_ms": statistics.mean(samples),
                "median_ms": statistics.median(samples),
                "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
                "p95_ms": sorted(samples)[(95 * len(samples) + 99) // 100 - 1],
            }
            for algorithm, samples in results.items()
        },
    }
    result["median_speedup"] = (
        result["methods"]["sha256"]["median_ms"]
        / result["methods"]["blake3"]["median_ms"]
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup < 1 or args.repetitions < 1:
        parser.error("warmup and repetitions must be positive")
    main(args)
