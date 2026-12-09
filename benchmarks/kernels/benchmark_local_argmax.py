#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark `LogitsProcessor.get_top_tokens` at TP > 1.

Arms, in one process: `full` (argmax over all-gathered logits), `torch` (the
torch reduction that other platforms run) and `fused` (the Triton kernels).
`--graph` replays every arm from a CUDA graph, as the drafter does, and
`--breakdown` also times the GEMM prefix and the fused tail's three steps.

    torchrun --nproc-per-node=8 benchmarks/kernels/benchmark_local_argmax.py --graph
"""

import argparse
import os

import torch
import torch.distributed as dist

import vllm.model_executor.layers.logits_processor as logits_processor
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    init_distributed_environment,
    initialize_model_parallel,
    tensor_model_parallel_all_gather,
)
from vllm.distributed.parallel_state import graph_capture
from vllm.model_executor.layers.local_argmax import pack_top, select_top
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead


def torch_path(fn):
    def run():
        logits_processor.HAS_TRITON = False
        try:
            return fn()
        finally:
            logits_processor.HAS_TRITON = True

    return run


def timed(fn, args) -> float:
    """Median per-call time in us over `args.reps` samples, max across ranks."""
    for _ in range(3):
        fn()

    def run():
        for _ in range(args.inner):
            fn()

    if args.graph:
        device = torch.device("cuda", torch.accelerator.current_device_index())
        with graph_capture(device) as ctx:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=ctx.stream):
                run()
        run = graph.replay
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(args.reps):
        dist.barrier()
        torch.accelerator.synchronize()
        start.record()
        run()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / args.inner)
    times = torch.tensor(samples, device="cuda")
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    return times.median().item()


def main(args):
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    torch.accelerator.set_device_index(local)
    init_distributed_environment(
        world, int(os.environ["RANK"]), "env://", local, backend="nccl"
    )
    initialize_model_parallel(tensor_model_parallel_size=world)
    head = ParallelLMHead(args.vocab, args.hidden, params_dtype=torch.bfloat16).cuda()
    gen = torch.Generator(device="cuda").manual_seed(dist.get_rank())
    head.weight.data.normal_(std=0.02, generator=gen)
    processor = logits_processor.LogitsProcessor(args.vocab)
    vocab_start = head.shard_indices.org_vocab_start_index

    def log(*a):
        if dist.get_rank() == 0:
            print(*a, flush=True)

    def make_hidden(rows):
        gen = torch.Generator(device="cuda").manual_seed(rows)
        hidden = torch.randn(rows, args.hidden, generator=gen, device="cuda")
        return hidden.to(torch.bfloat16)

    log(f"tp={world} vocab={args.vocab} hidden={args.hidden} graph={args.graph}")
    log(
        f"{'rows':>6} {'full us':>9} {'torch us':>9} {'fused us':>9} "
        f"{'torch/fused':>12} {'full/fused':>11} {'identical':>10}"
    )
    for rows in args.sizes:
        hidden = make_hidden(rows)

        def full(h=hidden):
            return processor(head, h).argmax(-1)

        def fused(h=hidden):
            return processor.get_top_tokens(head, h)

        top = fused()
        same = torch.equal(top, full()) and torch.equal(top, torch_path(fused)())
        t_full, t_torch, t_fused = (
            timed(f, args) for f in (full, torch_path(fused), fused)
        )
        log(
            f"{rows:>6} {t_full:>9.1f} {t_torch:>9.1f} {t_fused:>9.1f} "
            f"{t_torch / t_fused:>11.2f}x {t_full / t_fused:>10.2f}x {same!s:>10}"
        )

    if not args.breakdown:
        return
    log("\n  rows  prefix us  pack us  gather us  select us")
    for rows in args.sizes:
        hidden = make_hidden(rows)
        logits = processor._apply_head(head, hidden, None)
        pairs = pack_top(logits, vocab_start)
        gathered = tensor_model_parallel_all_gather(pairs, dim=0)
        steps = (
            lambda h=hidden: processor._mask_outside_vocab(
                processor._apply_head(head, h, None), head
            ),
            lambda lg=logits: pack_top(lg, vocab_start),
            lambda p=pairs: tensor_model_parallel_all_gather(p, dim=0),
            lambda g=gathered: select_top(g, world),
        )
        t = [timed(f, args) for f in steps]
        log(f"{rows:>6} {t[0]:>10.1f} {t[1]:>8.1f} {t[2]:>10.1f} {t[3]:>10.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--vocab", type=int, default=129280)
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument(
        "--sizes",
        type=lambda s: [int(x) for x in s.split(",")],
        default="1,8,24,64,128,256,512,1024,2048",
    )
    p.add_argument("--reps", type=int, default=25)
    p.add_argument("--inner", type=int, default=30)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--breakdown", action="store_true")
    with set_current_vllm_config(VllmConfig()), torch.no_grad():
        main(p.parse_args())
