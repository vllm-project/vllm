# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run on each build in a fresh process. CSV to stdout, warmup outside the timer."""

import argparse
import csv
import itertools
import statistics
import sys
import time

import torch

from vllm import _custom_ops as ops


def measure(fn, repeats, samples):
    for _ in range(10):
        fn()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    for _ in range(repeats):
        fn()
    graph.capture_end()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    replay, eager = [], []
    for _ in range(samples + 3):
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        replay.append(start.elapsed_time(stop) * 1000 / repeats)
        t0 = time.perf_counter_ns()
        for _ in range(repeats):
            fn()
        torch.accelerator.synchronize()
        eager.append((time.perf_counter_ns() - t0) / (1000 * repeats))
    return statistics.median(replay[3:]), statistics.median(eager[3:])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 4, 8, 32, 512])
    parser.add_argument("--hidden", type=int, nargs="+", default=[2048, 4096, 8192])
    parser.add_argument("--topk", type=int, nargs="+", default=[4, 6, 8, 10, 16])
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument(
        "--local-experts",
        type=int,
        help="Only run mapped reductions, with this many local slots per token",
    )
    args = parser.parse_args()
    if args.local_experts is not None and not 0 <= args.local_experts <= min(args.topk):
        parser.error("--local-experts must be between 0 and the smallest top-k")
    torch.manual_seed(args.seed)
    writer = csv.writer(sys.stdout)
    writer.writerow(["t", "h", "k", "dtype", "ep", "local", "graph_us", "eager_us"])
    with torch.cuda.stream(torch.cuda.Stream()):
        cases = itertools.product(
            args.tokens,
            args.hidden,
            args.topk,
            (torch.bfloat16, torch.float16),
            (False, True) if args.local_experts is None else (True,),
        )
        for t, h, k, dtype, ep in cases:
            x = torch.randn(t, k, h, device="cuda", dtype=dtype)
            y = torch.empty(t, h, device="cuda", dtype=dtype)
            ids = mapping = None
            if ep:
                ids = torch.randint(128, (t, k), dtype=torch.int32, device="cuda")
                mapping = torch.arange(128, dtype=torch.int32, device="cuda")
                mapping[::2] = -1
                if args.local_experts is not None:
                    order = torch.rand(t, k, device="cuda").argsort(dim=-1)
                    ids = (order * 2 + (order < args.local_experts)).to(torch.int32)
                    mapping = torch.arange(2 * k, dtype=torch.int32, device="cuda")
                    mapping[::2] = -1

            def call(x=x, y=y, ids=ids, mapping=mapping):
                ops.moe_sum(x, y, ids, mapping)

            times = measure(call, 32 if t <= 64 else 4, args.samples)
            writer.writerow([t, h, k, dtype, int(ep), args.local_experts, *times])


if __name__ == "__main__":
    main()
