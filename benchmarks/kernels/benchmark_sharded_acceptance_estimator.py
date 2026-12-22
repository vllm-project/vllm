# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Benchmark draft argmax and acceptance prediction, excluding the LM head.

Run on one CUDA node with, for example:
    torchrun --standalone --nproc-per-node=4 \
        benchmarks/kernels/benchmark_sharded_acceptance_estimator.py
"""

import argparse
import os
import statistics
from collections.abc import Callable

import torch
import torch.distributed as dist

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    tensor_model_parallel_all_gather,
)
from vllm.distributed.parallel_state import (
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
    OnlineAcceptanceEstimator,
)


def capture(run: Callable[[], torch.Tensor]):
    group = get_tp_group()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    stream.synchronize()
    dist.barrier(group=group.cpu_group)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = run()
    torch.cuda.current_stream().wait_stream(stream)
    dist.barrier(group=group.cpu_group)
    return graph, output, stream


@torch.inference_mode()
def benchmark(rows: int, vocab: int, dtype: torch.dtype, samples: int) -> None:
    group = get_tp_group()
    tp_size = group.world_size
    rank = group.rank_in_group
    device = torch.device(f"cuda:{torch.accelerator.current_device_index()}")
    width = (vocab + tp_size - 1) // tp_size
    start = rank * width
    valid_width = max(min(vocab - start, width), 0)
    torch.manual_seed(17 + rank)
    local = torch.randn(rows, width, device=device, dtype=dtype)
    local[:, valid_width:] = float("-inf")
    slots = torch.arange(rows, device=device)
    step = torch.tensor(0, device=device)
    temperature = torch.ones(rows, device=device)
    full = OnlineAcceptanceEstimator(rows, 1, device)
    sharded = OnlineAcceptanceEstimator(rows, 1, device)
    full_probs = torch.empty(rows, 1, device=device)
    sharded_probs = torch.empty_like(full_probs)

    def full_vocab() -> torch.Tensor:
        logits = tensor_model_parallel_all_gather(local, dim=-1)[:, :vocab]
        tokens = greedy_argmax(logits)
        full.predict(logits, slots, step, full_probs, temperature)
        return tokens

    def sharded_vocab() -> torch.Tensor:
        return sharded.predict_sharded(
            local[:, :valid_width],
            slots,
            step,
            sharded_probs,
            temperature,
            start,
            tp_size,
        )

    torch.testing.assert_close(full_vocab(), sharded_vocab(), rtol=0, atol=0)
    torch.testing.assert_close(full_probs, sharded_probs)
    graphs = [capture(full_vocab), capture(sharded_vocab)]
    barrier = torch.zeros(1, device=device)
    timings: list[list[float]] = [[], []]
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for i in range(10 + samples):
        # Alternate order and time the production operation, including the
        # collective, with a common device rendezvous outside the interval.
        for j in (i % 2, 1 - i % 2):
            dist.all_reduce(barrier, group=group.device_group)
            begin.record()
            graphs[j][0].replay()
            end.record()
            end.synchronize()
            elapsed = torch.tensor(begin.elapsed_time(end) * 1000, device=device)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=group.device_group)
            if i >= 10:
                timings[j].append(elapsed.item())
    if rank == 0:
        baseline, candidate = map(statistics.median, timings)
        print(
            f"TP={tp_size} rows={rows:4d} vocab={vocab:6d} {dtype}: "
            f"full={baseline:.2f} us sharded={candidate:.2f} us "
            f"speedup={baseline / candidate:.3f}x"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 16, 64, 256, 512])
    parser.add_argument("--vocab", type=int, nargs="+", default=[32768, 151936, 256000])
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = parser.parse_args()
    assert min(args.rows) > 0 and min(args.vocab) > 0 and args.samples > 0
    torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment()
        initialize_model_parallel(tensor_model_parallel_size=dist.get_world_size())
        try:
            if dist.get_rank() == 0:
                print(torch.cuda.get_device_name(), "CUDA-graph replay (warm buffers)")
            for vocab in args.vocab:
                for rows in args.rows:
                    benchmark(rows, vocab, getattr(torch, args.dtype), args.samples)
        finally:
            cleanup_dist_env_and_memory()


if __name__ == "__main__":
    main()
