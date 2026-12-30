# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure KV offload manager lookup and commit latency without a GPU or I/O.

    python benchmarks/kv_offload/benchmark_manager.py --num-keys 256 11520
    python benchmarks/kv_offload/benchmark_manager.py --manager cpu

Mixed scenarios alternate between CPU and secondary hits, starting with CPU.
For commit misses, all other keys live in the secondary tier (in the CPU
cache for --manager cpu). CPU hits include releasing the pins. Secondary
hits include queuing promotions, but not submitting or cancelling them.
"""

import argparse
import gc
import math
import statistics
import threading
import time
from itertools import cycle
from unittest.mock import Mock

from tabulate import tabulate

from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadingManager,
    OffloadingSpec,
    OffloadKey,
    ReqContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.tiering.base import ParentContext
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)

LOOKUPS = {
    "lookup-miss": (LookupResult.MISS,),
    "lookup-cpu-hit": (LookupResult.HIT,),
    "lookup-secondary-hit": (LookupResult.HIT_PENDING,),
    "lookup-mixed": (LookupResult.HIT, LookupResult.HIT_PENDING),
}
SCENARIOS = (
    *LOOKUPS,
    "commit-cpu-hit-release",
    "commit-secondary-hit",
    "commit-mixed",
    "commit-first-miss",
    "commit-middle-miss",
    "commit-last-miss",
)


def _seed_cpu(
    cpu: CPUOffloadingManager, keys: list[OffloadKey], positions: list[int]
) -> None:
    writer = ReqContext(req_id="writer")
    trigger = StoreTrigger.ON_COMPUTE
    cpu.on_new_request(writer)
    stored = cpu.prepare_store(keys, positions, writer, trigger=trigger)
    assert stored is not None and stored.keys_to_store == keys
    cpu.complete_store(keys, positions, writer, trigger=trigger)
    cpu.on_request_finished(writer)


def _make_manager(
    mode: str, scenario: str, keys: list[OffloadKey], positions: list[int]
) -> OffloadingManager:
    n = len(keys)
    missing = {
        "commit-first-miss": 0,
        "commit-middle-miss": n // 2,
        "commit-last-miss": n - 1,
    }.get(scenario)
    resident = keys
    if missing is not None:
        resident = keys[:missing] + keys[missing + 1 :]
        positions = positions[:missing] + positions[missing + 1 :]

    if mode == "cpu":
        cpu = CPUOffloadingManager(num_chunks=n)
        if scenario != "lookup-miss" and resident:
            with cpu.lock:
                _seed_cpu(cpu, resident, positions)
        return cpu

    lock = threading.Lock()
    primary = CPUPrimaryTierOffloadingManager(num_chunks=n, mmap_region=None)
    parent = ParentContext(lock, primary.get_kv_memoryview())
    # The example tier only needs key presence, so no model spec or KV data.
    secondary = ExampleSecondaryTierManager(
        Mock(spec=OffloadingSpec), parent, "example"
    )
    manager = TieringOffloadingManager(lock, primary, [secondary])
    with manager.lock:
        if scenario in ("lookup-cpu-hit", "commit-cpu-hit-release"):
            _seed_cpu(primary, keys, positions)
        elif scenario.endswith("-mixed"):
            _seed_cpu(primary, keys[::2], positions[::2])
            secondary.chunks.update(dict.fromkeys(keys[1::2], True))
        elif scenario != "lookup-miss":
            secondary.chunks.update(dict.fromkeys(resident, True))
    return manager


def _measure(
    manager: OffloadingManager,
    scenario: str,
    keys: list[OffloadKey],
    positions: list[int],
    ctx: ReqContext,
) -> int:
    expected = LOOKUPS.get(scenario)
    if expected is not None:
        start = time.perf_counter_ns()
        results = manager.lookup(keys, ctx)
        elapsed = time.perf_counter_ns() - start
        assert len(results) == len(keys)
        assert all(r is want for r, want in zip(results, cycle(expected)))
        return elapsed

    release = scenario == "commit-cpu-hit-release"
    start = time.perf_counter_ns()
    plan = manager.commit_hits(keys, positions, ctx)
    if release:
        manager.commit_hits([], [], ctx)
    elapsed = time.perf_counter_ns() - start
    if scenario.endswith("-miss"):
        assert plan is None
    else:
        assert plan is not None and plan.readable == release
        assert len(plan.sources) == len(keys)
    return elapsed


def benchmark(
    mode: str, scenario: str, num_keys: int, warmup: int, iterations: int
) -> tuple[float, float]:
    keys = [make_offload_key(i.to_bytes(8, "big"), 0) for i in range(num_keys)]
    positions = [16 * (i + 1) for i in range(num_keys)]
    manager = _make_manager(mode, scenario, keys, positions)
    samples = []
    try:
        gc.collect()
        for i in range(warmup + iterations):
            # Use a fresh request so we never time a re-commit of a waiting plan.
            ctx = ReqContext(req_id=str(i))
            with manager.lock:
                manager.on_new_request(ctx)
                elapsed = _measure(manager, scenario, keys, positions, ctx)
                manager.on_request_finished(ctx)
                # Drain per-key metrics outside the timed region on every iteration.
                manager.on_step_end(StepEndContext())
            if i >= warmup:
                samples.append(elapsed / 1000)
    finally:
        manager.shutdown()
    samples.sort()
    return statistics.median(samples), samples[math.ceil(0.95 * iterations) - 1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manager", choices=("cpu", "tiering"), default="tiering")
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS)
    parser.add_argument(
        "--num-keys", type=int, nargs="+", default=[16, 256, 1024, 4096, 11520]
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--num-iterations", type=int, default=100)
    args = parser.parse_args()
    if min(args.num_keys) < 1 or args.num_iterations < 1 or args.warmup < 0:
        parser.error("key counts and iterations must be positive, warmup nonnegative")

    supported = [
        s
        for s in SCENARIOS
        if args.manager == "tiering" or not s.endswith(("-secondary-hit", "-mixed"))
    ]
    scenarios = args.scenarios or supported
    if not set(scenarios).issubset(supported):
        parser.error("secondary and mixed hits require --manager tiering")
    if 1 in args.num_keys and any(s.endswith("-mixed") for s in args.scenarios or ()):
        parser.error("mixed scenarios require at least two keys")

    rows = []
    for scenario in scenarios:
        for n in args.num_keys:
            if n == 1 and scenario.endswith("-mixed"):
                continue
            median, p95 = benchmark(
                args.manager, scenario, n, args.warmup, args.num_iterations
            )
            rows.append([args.manager, scenario, n, median, p95])
    print(f"Warmup: {args.warmup}, iterations: {args.num_iterations}")
    headers = ["Manager", "Scenario", "Keys", "Median (us)", "P95 (us)"]
    print(tabulate(rows, headers=headers, floatfmt=".3f"))


if __name__ == "__main__":
    main()
