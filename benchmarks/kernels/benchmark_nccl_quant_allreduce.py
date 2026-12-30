# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the INT8-compressed NCCL all-reduce against the BF16 one.

    torchrun --nproc_per_node=<tp> \
        benchmarks/kernels/benchmark_nccl_quant_allreduce.py [--hidden 5120] \
        [--tokens 512 1024 2048 4096 8192]

Prints time per call for both paths, the speedup, and the relative RMS error of
both results against an FP32 all-reduce of the same BF16 inputs.
"""

import argparse
import os
import time

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.nccl_quant_all_reduce import (
    nccl_quant_all_reduce,
)
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator


def timed(fn, iters: int) -> float:
    for _ in range(3):
        fn()
    torch.accelerator.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.accelerator.synchronize()
    return (time.perf_counter() - start) / iters * 1e3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192]
    )
    args = parser.parse_args()

    dist.init_process_group("gloo")
    rank = dist.get_rank()
    torch.accelerator.set_device_index(int(os.environ.get("LOCAL_RANK", rank)))
    device = torch.device("cuda", torch.accelerator.current_device_index())
    comm = PyNcclCommunicator(group=dist.group.WORLD, device=device)
    gen = torch.Generator(device=device).manual_seed(rank)
    if rank == 0:
        name = torch.cuda.get_device_name()
        print(f"world_size={comm.world_size} hidden={args.hidden} {name}")
        cols = (
            "tokens",
            "MiB",
            "nccl_ms",
            "int8_ms",
            "speedup",
            "err_int8",
            "err_bf16",
        )
        print(" ".join(f"{c:>9}" for c in cols))
    for tokens in args.tokens:
        x = torch.randn(tokens, args.hidden, generator=gen, device=device)
        x[:, :8] *= 30
        x = x.to(torch.bfloat16)
        ref = comm.all_reduce(x.float().contiguous())
        rms = ref.pow(2).mean().sqrt()
        err8 = (
            (nccl_quant_all_reduce(x, comm).float() - ref).pow(2).mean().sqrt() / rms
        ).item()
        err16 = ((comm.all_reduce(x).float() - ref).pow(2).mean().sqrt() / rms).item()
        iters = 30 if tokens <= 2048 else 10
        t16 = timed(lambda x=x: comm.all_reduce(x), iters)
        t8 = timed(lambda x=x: nccl_quant_all_reduce(x, comm), iters)
        if rank == 0:
            row = (tokens, x.numel() * 2 / 2**20, t16, t8, t16 / t8, err8, err16)
            print(" ".join(f"{v:>9.4g}" for v in row))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
