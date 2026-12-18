# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sweep CuTe DSL skinny GEMM configs against cuBLAS under CUDA graph replay.

Times whole graph replays with CUDA events (not CUPTI kernel durations), so
graph-node gaps such as the counter memset cuBLAS inserts before some GEMMs
are included. Weights rotate past the L2 so every call reads them from HBM.
Prints a plan dict for `skinny_gemm_plans.py` with the entries that beat
cuBLAS by more than `--min-speedup`.

Example (Muse Glimmer local shapes):
    python3 benchmarks/kernels/benchmark_skinny_gemm.py \
        --shapes 4608x6656 4096x6656 6656x4096 6656x19968 39936x6656
"""

import argparse
import itertools
import statistics

import torch

from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
    row_stride_ok,
    shape_dynamic_skinny_gemm,
)
from vllm.utils.argparse_utils import FlexibleArgumentParser

L2_TARGET_BYTES = 400 * 1024**2  # 400 MB
REPLAYS, ROUNDS, WARMUP = 10, 5, 5


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def time_graph(calls: list) -> float:
    """Median over rounds of per-call replay time, in microseconds."""
    for call in calls:
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(2):
            for call in calls:
                call()
    for _ in range(WARMUP):
        graph.replay()
    events = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(ROUNDS)]
    for s, e in events:
        s.record()
        for _ in range(REPLAYS):
            graph.replay()
        e.record()
    torch.cuda.synchronize()
    n = REPLAYS * len(calls) * 2
    return statistics.median(s.elapsed_time(e) * 1e3 / n for s, e in events)


def candidates(m: int, n: int, k: int):
    for block, opb, unroll, vw in itertools.product(
        (32, 64, 128, 224, 256), (1, 2, 3, 4), (1, 2, 4), (4, 8)
    ):
        if n % opb == 0 and k % (block * vw) == 0:
            yield SkinnyGemmConfig(m, block, opb, unroll, vw, static_k=k)


def benchmark(m: int, n: int, k: int, min_speedup: float):
    x = torch.randn(m, k, dtype=torch.bfloat16)
    slots = max(2, ceil_div(L2_TARGET_BYTES, n * k * 2))
    ws = [torch.randn(n, k, dtype=torch.bfloat16) * 0.05 for _ in range(slots)]

    def cublas(x, w):
        return lambda: torch.mm(x, w.t())

    def skinny_gemm(x, w, cfg):
        return lambda: shape_dynamic_skinny_gemm(x, w, cfg)

    ref = cublas(x, ws[0])()
    base = time_graph([cublas(x, w) for w in ws])
    best = None
    for cfg in candidates(m, n, k):
        if not row_stride_ok(x, cfg):
            continue
        try:
            out = skinny_gemm(x, ws[0], cfg)()
        except Exception as e:  # unsupported config
            print(f"    skip {cfg}: {type(e).__name__}: {str(e)[:80]}")
            continue
        torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)
        us = time_graph([skinny_gemm(x, w, cfg) for w in ws])
        if best is None or us < best[1]:
            best = (cfg, us)
    gbps = lambda us: (m * k + n * k + m * n) * 2 / (us * 1e3)
    if best is None:
        print(f"  ({n}, {k}) M={m}: ({n}, {k}) M={m}: no valid skinny config")
        return None
    cfg, us = best
    speedup = base / us
    print(
        f"  ({n}, {k}) M={m}: cuBLAS {base:7.2f}us ({gbps(base):5.0f} GB/s)"
        f"  skinny {us:7.2f}us ({gbps(us):5.0f} GB/s) x{speedup:.3f}  {cfg}"
    )
    return cfg if speedup > min_speedup else None


def main(args: argparse.Namespace) -> None:
    torch.set_default_device("cuda")
    torch.manual_seed(0)
    print(f"GPU: {torch.cuda.get_device_name()} {torch.cuda.get_device_capability()}")

    plans = {}
    for shape in args.shapes:
        n, k = map(int, shape.lower().split("x"))
        for m in args.tokens:
            if (cfg := benchmark(m, n, k, args.min_speedup)) is not None:
                plans.setdefault((n, k), {})[m] = cfg
    print("\nPlan entries beating cuBLAS by more than", args.min_speedup)
    for (n, k), plan in plans.items():
        print(f"    ({n}, {k}): {{")
        for m, c in plan.items():
            print(f"        {m}: {c!r},")
        print("    },")


if __name__ == "__main__":
    parser = FlexibleArgumentParser(description=__doc__)
    parser.add_argument("--shapes", nargs="+", required=True, help="local NxK weights")
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--min-speedup", type=float, default=1.05)
    args = parser.parse_args()
    main(args)
