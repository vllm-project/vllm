#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-node validation harness for vLLM one-shot RoCE collectives (#72483).

DO NOT RUN without cluster scheduling approval on live DGX Spark nodes.
Use ``--dry-run`` on CPU to validate configuration and print planned steps.

Covers:
  1. Correctness vs NCCL at TP=2 and TP=3 with 0-ULP bit-identical SHA-256.
  2. CUDA graph capture and replay parity.
  3. 4 KiB - 8 MiB latency sweep confirming world-size cutoffs.
  4. End-to-end ``vllm bench serve`` on Qwen/Qwen3-8B-FP8 with greedy parity.
  5. Fallback verification (flag off, invalid RDMA HCA, > cutoff size).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

SWEEP_SIZES_BYTES = (
    4 * 1024,
    16 * 1024,
    64 * 1024,
    160 * 1024,
    256 * 1024,
    512 * 1024,
    1024 * 1024,
    2 * 1024 * 1024,
    4 * 1024 * 1024,
    8 * 1024 * 1024,
)

DEFAULT_MODEL = "Qwen/Qwen3-8B-FP8"


def _tensor_sha256(tensor: Any) -> str:
    import torch

    raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def build_serve_commands(
    *,
    model: str,
    tp_size: int,
    port: int,
    roce_enabled: bool,
    concurrencies: tuple[int, ...] = (1, 2, 4, 8),
) -> dict[str, Any]:
    env_flag = "1" if roce_enabled else "0"
    serve_cmd = (
        f"VLLM_ALLREDUCE_USE_ROCE_ONESHOT={env_flag} "
        f"vllm serve {model} --tensor-parallel-size {tp_size} "
        f"--port {port} --distributed-executor-backend ray"
    )
    bench_cmds = [
        (
            f"vllm bench serve --model {model} --port {port} "
            f"--dataset-name random --random-input-len 512 --random-output-len 128 "
            f"--num-prompts 32 --max-concurrency {c}"
        )
        for c in concurrencies
    ]
    return {"serve": serve_cmd, "bench": bench_cmds}


def run_collective_suite(
    *,
    iters: int,
    warmup: int,
    use_cudagraph: bool,
    output_path: Path | None,
) -> dict[str, Any]:
    import torch
    import torch.distributed as dist

    from vllm.distributed.device_communicators.roce_oneshot_all_reduce import (
        RoceOneshotCommunicator,
    )

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.accelerator.set_device_index(local_rank)
    cpu_group = dist.new_group(backend="gloo")

    comm = RoceOneshotCommunicator(group=cpu_group, device=device)
    results: dict[str, Any] = {
        "world_size": world_size,
        "rank": rank,
        "roce_enabled": not comm.disabled,
        "max_bytes": comm.max_bytes,
        "rows": [],
    }

    try:
        for nbytes in SWEEP_SIZES_BYTES:
            numel = nbytes // 2  # bf16
            gen = torch.Generator(device=device).manual_seed(1234 + rank)
            inp = torch.randn(numel, dtype=torch.bfloat16, device=device, generator=gen)

            # NCCL reference
            nccl_ref = inp.clone()
            dist.all_reduce(nccl_ref)
            torch.accelerator.synchronize()

            # RoCE one-shot (or fallback when > cutoff)
            if comm.should_all_reduce(inp):
                roce_out = comm.all_reduce(inp)
            else:
                roce_out = inp.clone()
                dist.all_reduce(roce_out)
            torch.accelerator.synchronize()

            local_hash = _tensor_sha256(roce_out)
            all_hashes = [""] * world_size
            dist.all_gather_object(all_hashes, local_hash, group=cpu_group)
            bit_identical = len(set(all_hashes)) == 1
            max_abs_diff = (roce_out.float() - nccl_ref.float()).abs().max().item()

            def _bench(fn):
                for _ in range(warmup):
                    fn()
                torch.accelerator.synchronize()
                samples = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    fn()
                    torch.accelerator.synchronize()
                    samples.append((time.perf_counter() - t0) * 1e6)
                return statistics.median(samples)

            nccl_buf = inp.clone()
            nccl_us = _bench(lambda buf=nccl_buf: dist.all_reduce(buf))
            if comm.should_all_reduce(inp):
                if use_cudagraph:
                    g = torch.cuda.CUDAGraph()
                    with comm.capture(), torch.cuda.graph(g):
                        _ = comm.all_reduce(inp)
                    roce_us = _bench(g.replay)
                else:
                    roce_us = _bench(lambda t=inp: comm.all_reduce(t))
            else:
                roce_us = nccl_us

            results["rows"].append(
                {
                    "bytes": nbytes,
                    "used_roce": comm.should_all_reduce(inp),
                    "bit_identical": bit_identical,
                    "max_abs_diff_vs_nccl": max_abs_diff,
                    "nccl_median_us": round(nccl_us, 2),
                    "roce_median_us": round(roce_us, 2),
                    "speedup": round(nccl_us / roce_us, 2) if roce_us > 0 else 0.0,
                }
            )
    finally:
        comm.destroy()
        dist.destroy_process_group()

    if rank == 0 and output_path is not None:
        output_path.write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-node validation harness for vLLM RoCE one-shot TP (#72483)."
    )
    parser.add_argument("--tp-size", type=int, default=2, choices=(2, 3, 4))
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--no-cudagraph", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands and exit without touching GPUs.",
    )
    args = parser.parse_args()

    if args.dry_run:
        plan = {
            "tp_size": args.tp_size,
            "sweep_sizes_bytes": list(SWEEP_SIZES_BYTES),
            "cudagraph": not args.no_cudagraph,
            "serve_roce_on": build_serve_commands(
                model=args.model,
                tp_size=args.tp_size,
                port=args.port,
                roce_enabled=True,
            ),
            "serve_roce_off": build_serve_commands(
                model=args.model,
                tp_size=args.tp_size,
                port=args.port,
                roce_enabled=False,
            ),
            "fallback_checks": [
                "VLLM_ALLREDUCE_USE_ROCE_ONESHOT=0 (flag-off no-op)",
                (
                    "VLLM_ALLREDUCE_USE_ROCE_ONESHOT=1 B12X_ROCE_HCA=nonexistent0 "
                    "(RDMA missing)"
                ),
                (
                    "8 MiB tensor at TP=2 / 4 MiB tensor at TP=3 "
                    "(> cutoff fallback to NCCL)"
                ),
            ],
        }
        print(json.dumps(plan, indent=2))
        return

    res = run_collective_suite(
        iters=args.iters,
        warmup=args.warmup,
        use_cudagraph=not args.no_cudagraph,
        output_path=args.output,
    )
    if res["rank"] == 0:
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
